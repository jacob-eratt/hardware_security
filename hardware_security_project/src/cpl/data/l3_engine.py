"""Python side of measure/l3probe.c on the Tiger Lake (i7-1185G7) L3.

The engine runs as a server (one command per line on stdin, one JSON reply per line). Run as
root through the passwordless rule (``sudo -n /usr/local/bin/l3probe``) it reads each 2 MiB
page's physical address, turns the prefetchers off, takes SCHED_FIFO and then drops root.

Lines are addressed as (set, idx): L3 per-slice index ``set`` (0..4095, bit 11 clear: the L2
pushers use set ^ 0x800) and candidate ``idx`` = page*8 + h, i.e. address
page_base + (h << 18) + (set << 6). Physical addresses are valid only while this engine
process lives, so slice classes are computed per process.

    with L3Engine() as e:
        t = e.ops([("f", 100, 5), ("a", 100, 5), ("a", 100, 5)])   # TSC cycles per 'a'
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ENGINE = "/usr/local/bin/l3probe"
THR_L3_DRAM = 120     # TSC cycles: <= is an L3 (or L2) hit, > is a DRAM access

# Published 4-slice hash for 4-core Intel client parts (Maurice et al., RAID 2015): slice bit b
# is the XOR (parity) of these physical-address bits. To be validated on this chip.
SLICE_BITS_4 = (
    (6, 10, 12, 14, 16, 17, 18, 20, 22, 24, 25, 26, 27, 28, 30, 32, 33, 35, 36),
    (7, 11, 13, 15, 17, 19, 20, 21, 22, 23, 24, 26, 28, 29, 31, 33, 34, 35, 37),
)


# The per-slice set index is PA bits 6-16 plus one hashed bit (not PA bit 17): the parity of these
# bits, measured by measure/experiments/tl_index_hash.py. Equivalent masks differ by the slice-hash
# bits. The first fit (bits 31-33 constant in that buffer) gave (18, 22, 26, 29), which is wrong for
# buffers where bits 31-33 vary (403 of 1227 evictions unexplained); a refit with bits 17-33 varying
# gave (18, 22, 26, 30), which explains both recordings equally well (38 and 18 unexplained).
HALF_BITS = (18, 22, 26, 30)


def half_of(pa: np.ndarray, bits=HALF_BITS) -> np.ndarray:
    """The hashed 12th set-index bit of each physical address."""
    pa = np.asarray(pa, dtype=np.uint64)
    par = np.zeros(pa.shape, dtype=np.uint64)
    for k in bits:
        par ^= (pa >> np.uint64(k)) & np.uint64(1)
    return par.astype(np.int64)


def set_of(pa: np.ndarray) -> np.ndarray:
    """Global L3 set id: slice * 4096 + (PA bits 6-16) * 2 + hashed bit."""
    pa = np.asarray(pa, dtype=np.uint64)
    return slice_of(pa) * 4096 + ((pa >> np.uint64(6)) & np.uint64(0x7FF)).astype(np.int64) * 2 + half_of(pa)


def slice_of(pa: np.ndarray, bits=SLICE_BITS_4) -> np.ndarray:
    pa = np.asarray(pa, dtype=np.uint64)
    out = np.zeros(pa.shape, dtype=np.int64)
    for b, sel in enumerate(bits):
        par = np.zeros(pa.shape, dtype=np.uint64)
        for k in sel:
            par ^= (pa >> np.uint64(k)) & np.uint64(1)
        out |= par.astype(np.int64) << b
    return out


class L3Engine:
    def __init__(self, core: int = 2, buf_mb: int = 256, sudo: bool = True, workdir: str | None = None):
        cmd = (["sudo", "-n", ENGINE] if sudo else [str(Path.home() / "l3_checks" / "l3probe")])
        cmd += ["--core", str(core), "--buf-mb", str(buf_mb)]
        self.dir = Path(workdir or tempfile.mkdtemp(prefix="l3e_"))
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, bufsize=1)
        r = self._read()
        if not r.get("ready"):
            raise RuntimeError(f"engine did not start: {r} {self.p.stderr.read()}")
        self.info = self.cmd("info")
        self.npages = int(self.info["buf_mb"]) // 2
        self.pa = self._pamap()

    def _read(self) -> dict:
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("engine exited: " + self.p.stderr.read())
        return json.loads(line)

    def cmd(self, line: str) -> dict:
        self.p.stdin.write(line + "\n"); self.p.stdin.flush()
        r = self._read()
        if not r.get("ok"):
            raise RuntimeError(f"{line!r} -> {r}")
        return r

    def _pamap(self) -> np.ndarray | None:
        f = self.dir / "pa.bin"
        r = self.cmd(f"pamap {f}")
        pa = np.fromfile(f, dtype=np.uint64)
        return pa if r["known"] == len(pa) and r["contiguous"] else None

    # ---- addresses -------------------------------------------------------
    def phys(self, set_: int, idx) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        return (self.pa[idx // 8] + (idx % 8).astype(np.uint64) * np.uint64(1 << 18)
                + np.uint64(set_ << 6)).astype(np.uint64)

    def slices(self, set_: int) -> np.ndarray:
        """Predicted slice of every candidate at index ``set_`` (published hash)."""
        return slice_of(self.phys(set_, np.arange(self.npages * 8)))

    # ---- measurements ----------------------------------------------------
    def ops(self, prog, npush: int = 32) -> np.ndarray:
        """prog: iterable of (op, set, idx), op in 'a' (timed) / 'l' / 'f'. Returns cycles per 'a'."""
        prog = list(prog)
        fi, fo = self.dir / "prog.txt", self.dir / "prog.out"
        with open(fi, "w") as f:
            f.write(f"{len(prog)}\n")
            f.writelines(f"{o} {s} {i}\n" for o, s, i in prog)
        self.cmd(f"ops {npush} {fi} {fo}")
        return np.fromfile(fo, dtype=np.uint16)

    def ops_pmc(self, prog, npush: int = 32):
        """Like ops, and op 'c' (set/idx ignored, give 0 0) snapshots the L2 eviction counters.
        Returns (cycles per 'a', counters per 'c' as an (n, 3) uint64 array with columns
        l2_lines_out.silent, l2_lines_out.non_silent, l2_lines_in.all). Needs
        kernel.perf_event_paranoid <= 2 (user-only counting)."""
        t = self.ops(prog, npush)
        pm = np.fromfile(str(self.dir / "prog.out") + ".pmc", dtype=np.uint64).reshape(-1, 3)
        return t, pm

    def evsel(self, set_: int, rows, trials: int = 10, npush: int = 32) -> np.ndarray:
        """rows: list of (x, [e1..ek]); eviction rate of x by the e's, per row."""
        fi, fo = self.dir / "evsel.txt", self.dir / "evsel.out"
        with open(fi, "w") as f:
            f.writelines(" ".join(map(str, [x, *es])) + "\n" for x, es in rows)
        self.cmd(f"evsel {set_} {trials} {npush} {fi} {fo}")
        return np.loadtxt(fo, ndmin=1)

    def close(self):
        if self.p.poll() is None:
            try:
                self.p.stdin.write("quit\n"); self.p.stdin.flush(); self.p.wait(timeout=10)
            except Exception:
                self.p.kill()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
