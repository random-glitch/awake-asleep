#!/bin/bash
# Make jtagd see only ONE card cable (the three OTMA FT232H have no serial, so jtagd shows one
# "OTMA FT232H" cable). jtagd is restarted with OTMA_USB_LOCATION (patched libjtag_hw_otma.so,
# ~/src/jtag-quartus-ft232h) so the plugin opens only that port. Then it is cable 1.
#   ~/aa_card/sel_cable.sh 1-1|1-2|1-3   (port 3 = card 00:10.0, 2 = 00:11.0, 1 = 00:1b.0)
# The USB bus number can change across VM boots (1 or 2): a bare port number, or the wrong bus,
# is mapped to whichever bus holds that FT232H port now.
# After a power cycle each FT232H needs one OpenOCD init (the jtag plugin skips MPSSE setup).
set -euo pipefail
want=${1:?usb port, e.g. 1-2}
pn=${want#*-}
for p in /sys/bus/usb/devices/[0-9]*-$pn; do
  [ -f $p/idProduct ] && [ "$(cat $p/idVendor):$(cat $p/idProduct)" = 0403:6014 ] && { want=$(basename $p); break; }
done
Q=$HOME/opt/quartus-25.1/quartus; export LC_ALL=C PATH=$Q/bin:$PATH
killall jtagd 2>/dev/null || true; sleep 1
for p in /sys/bus/usb/devices/[0-9]*-[0-9]*; do
  [[ $(basename $p) == *:* ]] && continue
  [ -f $p/idProduct ] && [ "$(cat $p/idVendor):$(cat $p/idProduct)" = 0403:6014 ] || continue
  port=$(basename $p); intf=$port:1.0
  if [ "$port" = "$want" ]; then
    [ -e /sys/bus/usb/drivers/ftdi_sio/$intf ] && echo $intf | sudo tee /sys/bus/usb/drivers/ftdi_sio/unbind >/dev/null
  else
    [ -e /sys/bus/usb/drivers/ftdi_sio/$intf ] || echo $intf | sudo tee /sys/bus/usb/drivers/ftdi_sio/bind >/dev/null 2>&1 || true
  fi
done
sleep 1
/usr/bin/openocd -f interface/ftdi/um232h.cfg -c "adapter usb location $want; adapter speed 6000; transport select jtag; jtag newtap auto0 tap -irlen 10 -expected-id 0x029070dd; init; exit" 2>&1 | grep -q "tap/device found: 0x029070dd" || { echo "no Stratix V on $want"; exit 1; }
OTMA_USB_LOCATION="${want%%-*}:${want#*-}" jtagd; sleep 3
jtagconfig 2>/dev/null | grep -q 029070DD || { echo "jtagd does not see the chain on $want"; exit 1; }
echo "cable 1 = $want"
