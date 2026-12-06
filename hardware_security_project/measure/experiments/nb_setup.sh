#!/bin/bash
# nanoBench setup + L2 sanity test on the Tiger Lake. Run as:  sudo bash ~/l3_checks/nb_setup.sh
set -e
NB=/home/jacob/l3_checks/nanoBench
PY=/home/jacob/train_env/bin/python          # has numpy (replPolicy.py needs it)
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }

echo "== load"; uptime
modprobe msr
wrmsr -a 0x1a4 15                            # all four prefetchers off (as in our recordings)
echo "prefetch MSR 0x1a4 on cpu0: $(rdmsr -p 0 0x1a4)"
if lsmod | grep -q "^nb "; then echo "nb module already loaded"
else echo "== insmod nb.ko"; sync; insmod $NB/kernel/nb.ko; echo "loaded OK"; fi
dmesg | tail -n 5

echo "== physically contiguous memory (64 MB)"
cd $NB && ./set-R14-size.sh 64M

cd $NB/tools/CacheAnalyzer
echo "== sanity 1: A B C A?   (A must be an L2 hit)"
$PY cacheSeq.py -level 2 -sets 10 -seq "A B C A?"
echo "== sanity 2: A + 24 other blocks, then A?   (20-way L2: A should be gone = miss)"
$PY cacheSeq.py -level 2 -sets 10 -seq "A B0 B1 B2 B3 B4 B5 B6 B7 B8 B9 B10 B11 B12 B13 B14 B15 B16 B17 B18 B19 B20 B21 B22 B23 A?"
echo "== done"
