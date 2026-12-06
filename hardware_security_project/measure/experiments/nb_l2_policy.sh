#!/bin/bash
# Tiger Lake L2 (1.25 MB, 20-way, 1024 sets): which known replacement policy matches the hardware?
# nanoBench replPolicy.py: random access sequences into one L2 set, hits counted by the L2 hit
# counter, compared with every deterministic policy in nanoBench's simulator (common policies +
# all QLRU variants). Two sets, to check that sets agree.
# Run as:  sudo bash ~/l3_checks/nb_l2_policy.sh      (needs nb_setup.sh run since the last boot)
set -e
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
lsmod | grep -q "^nb " || { echo "nb module not loaded: run nb_setup.sh first"; exit 1; }
PY=/home/jacob/train_env/bin/python
OUT=/home/jacob/l3_checks/nb_l2
mkdir -p $OUT
cd /home/jacob/l3_checks/nanoBench/tools/CacheAnalyzer
echo "load: $(uptime)"
echo "prefetch MSR 0x1a4: $(rdmsr -p 0 0x1a4)   core clock: $(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq) kHz"
for S in 10 600; do
    echo "== L2 set $S  ($(date +%H:%M:%S))"
    $PY -W ignore replPolicy.py -level 2 -sets $S -allQLRUVariants -best -nRandSeq 100 -lRandSeq 50 \
        -output $OUT/replPolicy_set$S.html 2>&1 | tee $OUT/replPolicy_set$S.log | tail -n 25
done
chown -R jacob:jacob $OUT
echo "== done ($(date +%H:%M:%S)); results in $OUT"
