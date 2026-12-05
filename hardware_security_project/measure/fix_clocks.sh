#!/bin/bash
# Pin core and L3 (uncore) clocks for timing measurements on the Tiger Lake, or restore defaults.
#   sudo bash fix_clocks.sh on     # core 2.4 GHz, turbo off, uncore 2.4 GHz
#   sudo bash fix_clocks.sh off    # back to powersave / turbo / uncore 0.4-3.6 GHz
# Settings last until reboot. Nothing is written to disk.
set -e
CPU=/sys/devices/system/cpu
UNC=$CPU/intel_uncore_frequency/package_00_die_00
F=2400000
case "$1" in
on)
    echo 1 > $CPU/intel_pstate/no_turbo
    for p in $CPU/cpufreq/policy*; do
        echo performance > $p/scaling_governor
        echo $F > $p/scaling_max_freq
        echo $F > $p/scaling_min_freq
    done
    echo $F > $UNC/max_freq_khz; echo $F > $UNC/min_freq_khz
    ;;
off)
    for p in $CPU/cpufreq/policy*; do
        echo powersave > $p/scaling_governor
        cat $p/cpuinfo_min_freq > $p/scaling_min_freq
        cat $p/cpuinfo_max_freq > $p/scaling_max_freq
    done
    echo 0 > $CPU/intel_pstate/no_turbo
    cat $UNC/initial_min_freq_khz > $UNC/min_freq_khz; cat $UNC/initial_max_freq_khz > $UNC/max_freq_khz
    ;;
*) echo "usage: $0 on|off"; exit 1 ;;
esac
echo "core: $(cat $CPU/cpufreq/policy0/scaling_governor) $(cat $CPU/cpufreq/policy0/scaling_min_freq)-$(cat $CPU/cpufreq/policy0/scaling_max_freq) kHz, no_turbo=$(cat $CPU/intel_pstate/no_turbo)"
echo "uncore: $(cat $UNC/min_freq_khz)-$(cat $UNC/max_freq_khz) kHz"
