#!/bin/bash
# Tiger Lake L2, round 2. Round 1 (nb_l2_policy.sh): best family QLRU_*_M1_*_U1 wrong on 10 of 200
# sequences, always with FEWER hits on the hardware than the policy predicts. Here:
#   a) repeatability: every sequence measured 3 times (-rep 3); a {a, b} entry in the table = varies
#   b) more pressure: longer random sequences (80 accesses) so the hit-age variants (H00/H10/H11/...)
#      that tied in round 1 get separated
# Run as:  sudo bash ~/l3_checks/nb_l2_policy2.sh     (~5 min; keep the machine quiet)
set -e
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
lsmod | grep -q "^nb " || { echo "nb module not loaded: run nb_setup.sh first"; exit 1; }
PY=/home/jacob/train_env/bin/python
OUT=/home/jacob/l3_checks/nb_l2
mkdir -p $OUT
cd /home/jacob/l3_checks/nanoBench/tools/CacheAnalyzer
echo "load: $(uptime)"
for S in 10 600; do
    echo "== L2 set $S  ($(date +%H:%M:%S))"
    $PY -W ignore replPolicy.py -level 2 -sets $S -allQLRUVariants -best -rep 3 -nRandSeq 100 -lRandSeq 80 \
        -output $OUT/r2_set$S.html > $OUT/r2_set$S.log 2>&1
done
chown -R jacob:jacob $OUT
echo "== done ($(date +%H:%M:%S)); results in $OUT"
