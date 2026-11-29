"""Run prefetch_probe under different prefetcher settings (MSR 0x1A4), as root.
Restores 0x5 (documented Goldmont prefetchers off) at the end."""
import glob
import os
import subprocess

MSR = 0x1A4
CPUS = sorted(glob.glob("/dev/cpu/*/msr"))


def write_all(v):
    ok = True
    for p in CPUS:
        fd = os.open(p, os.O_RDWR)
        try:
            os.pwrite(fd, int(v).to_bytes(8, "little"), MSR)
        except OSError as e:
            ok = False
            print(f"   write 0x{v:x} to {p} rejected: {e}")
        os.close(fd)
    return ok


def read0():
    fd = os.open(CPUS[0], os.O_RDONLY)
    v = int.from_bytes(os.pread(fd, 8, MSR), "little")
    os.close(fd)
    return v


subprocess.run(["modprobe", "msr"], check=True)
print("CPUs with an MSR device:", CPUS, " current 0x1A4 =", hex(read0()))
try:
    for v, label in ((0x5, "documented prefetchers OFF (current setting)"),
                     (0x0, "all prefetchers ON (comparison)"),
                     (0xF, "also undocumented bits 1 and 3 set")):
        print(f"\n######## 0x1A4 = 0x{v:x}: {label}")
        if not write_all(v):
            print("   (not accepted -> skipping this setting)")
            continue
        print("   read back:", hex(read0()))
        r = subprocess.run(["/tmp/prefetch_probe", "58", "94"], capture_output=True, text=True)
        print(r.stdout.rstrip() or r.stderr)
finally:
    write_all(0x5)
    print("\nrestored 0x1A4 =", hex(read0()))
