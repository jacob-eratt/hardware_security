#!/bin/bash
# One-time setup: root-owned copy of the L3 engine, runnable by jacob with sudo and no password.
set -e
modprobe msr
install -o root -g root -m 755 /home/jacob/l3_checks/l3probe /usr/local/bin/l3probe
echo "jacob ALL=(root) NOPASSWD: /usr/local/bin/l3probe" > /etc/sudoers.d/l3probe
chmod 440 /etc/sudoers.d/l3probe
visudo -cf /etc/sudoers.d/l3probe
echo "installed"
