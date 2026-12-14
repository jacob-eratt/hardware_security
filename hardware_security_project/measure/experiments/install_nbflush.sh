#!/bin/bash
# One-time setup on the Tiger Lake: root-owned copy of nbflush (WBINVD through nanoBench), runnable
# by jacob with sudo and no password. Run as:  sudo bash ~/l3_checks/install_nbflush.sh
# Undo:  sudo rm /usr/local/sbin/nbflush /etc/sudoers.d/nbflush; sudo rm -r /usr/local/lib/nbflush
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
install -d -o root -g root -m 755 /usr/local/lib/nbflush
printf '\x0f\x09' > /usr/local/lib/nbflush/wbinvd.bin           # wbinvd (not 0f 08 = invd)
chown root:root /usr/local/lib/nbflush/wbinvd.bin; chmod 644 /usr/local/lib/nbflush/wbinvd.bin
objdump -D -b binary -mi386:x86-64 /usr/local/lib/nbflush/wbinvd.bin | tail -1
install -o root -g root -m 755 /home/jacob/l3_checks/nbflush /usr/local/sbin/nbflush
echo "jacob ALL=(root) NOPASSWD: /usr/local/sbin/nbflush" > /etc/sudoers.d/nbflush
chmod 440 /etc/sudoers.d/nbflush
visudo -cf /etc/sudoers.d/nbflush
echo "== test run"
time /usr/local/sbin/nbflush
dmesg | tail -n 3
echo "installed"
