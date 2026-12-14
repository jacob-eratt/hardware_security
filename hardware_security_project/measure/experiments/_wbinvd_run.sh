#!/bin/bash
# Test 1 (RESULTS 12-06): does WBINVD before each run make repeat recordings agree?
# Needs install_nbflush.sh done once. Same programs as tl_reset_{E,F} (SEED 1206, 300 programs).
cd ~/l3_checks
export PYTHONPATH=py REPEAT=1 SEED=1206
PY=~/train_env/bin/python
sudo -n /usr/local/sbin/nbflush || { echo "nbflush not installed"; exit 1; }
$PY tl_wbinvd_check.py flushcheck 3 > wbinvd_flushcheck.log 2>&1
echo "flushcheck done $(date +%T)"
for cfg in "G_wbinvd_fill_pre150 150" "H_wbinvd_fill_pre600 600"; do
  set -- $cfg
  OUT=tl_reset_$1 PRELUDE=$2 WIPE=24 FILL=1 NBFLUSH=1 $PY tl_keepdrop_program.py record 300 $(( $2 + 750 )) > rec_reset_$1.log 2>&1
  echo "$1 done $(date +%T)"
done
$PY tl_wipe_check.py compare tl_reset_A_pre150 tl_reset_B_pre600 tl_reset_E_fill_pre150 tl_reset_F_fill_pre600 \
    tl_reset_G_wbinvd_fill_pre150 tl_reset_H_wbinvd_fill_pre600 > wbinvd_compare.log 2>&1
echo "all done $(date +%T)"
