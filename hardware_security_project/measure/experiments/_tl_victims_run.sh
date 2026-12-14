#!/bin/bash
# Tiger Lake L3 leader-set victim recording (cpl.data.tl_probe_victims). ONE recorder at a time:
# two in parallel slow each other's L3 hits past the 160-cycle threshold (self-test failed).
# Test sets first (separate seeds): set 5 and set 41 (never trained on). Then train chunks of 600
# programs, alternating leader sets 5 and 20, until tl_victims/STOP exists or CHUNKS are done.
cd ~/l3_checks
PY=~/train_env/bin/python
COMMON="--pools 13 16 20 24 --families uniform loop hotcold --len-min 120 --len-max 240 --repeats 4 --validate-pools 13 --truncate-min 40"
rec() { PYTHONPATH=pyv $PY -m cpl.data.tl_probe_victims $COMMON "$@"; }
mkdir -p tl_victims
rec --tl-set 5  --n-streams 300 --split test --seed 9005 --out tl_victims/test_s5  > tl_victims/test_s5.log 2>&1;  echo "test_s5 done $(date +%T)"
rec --tl-set 41 --n-streams 300 --split test --seed 9041 --out tl_victims/test_s41 > tl_victims/test_s41.log 2>&1; echo "test_s41 done $(date +%T)"
for c in $(seq 1 ${CHUNKS:-30}); do
  [ -e tl_victims/STOP ] && break
  s=$([ $((c % 2)) = 1 ] && echo 5 || echo 20)
  rec --tl-set $s --n-streams 600 --split train --seed $((7000 + c)) --out tl_victims/train_c${c}_s$s > tl_victims/train_c${c}_s$s.log 2>&1
  echo "chunk $c (set $s) done $(date +%T)"
done
echo "all done $(date +%T)"
