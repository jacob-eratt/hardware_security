"""Self-test several L2 sets (incl. page-edge line indices) with --set, normal and ASan builds."""
import subprocess

for exe in ("/tmp/cacheprobe_asan", "/home/hardwaresecurity/hw_two_level/hardware_security_project/measure/cacheprobe"):
    for S in (0, 1, 2, 31, 32, 63, 64, 517, 960, 1022, 1023):
        r = subprocess.run([exe, "--stream", "--tiers", "--set", str(S), "--core", "0", "--ways", "16", "--pool", "24",
                            "--repeats", "32", "--buf-mb", "128", "--l1-ways", "6", "--precond-cycle", "none,thrash",
                            "--in", "/tmp/t3.txt", "--out", "/tmp/t3_out.txt"], capture_output=True, text=True)
        st = [l.split("capacity: ")[1].split(" lines")[0] + ("(thrash)" if "thrash" in l else "")
              for l in r.stderr.splitlines() if l.startswith("[selftest]")]
        name = exe.rsplit("/", 1)[-1]
        err = [l for l in r.stderr.splitlines() if "ERROR" in l or l.startswith("[err]")][:1]
        print(f"{name:16s} set {S:4d}: exit {r.returncode:3d}  selftest {' '.join(st)} {err}")
