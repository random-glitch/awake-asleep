#!/bin/bash
# Quartus 25.1 no longer catalogs the Stratix V Avalon-MM PCIe hard IP (altera_pcie_sv_hip_avmm),
# though it still ships its RTL and parameter scripts; the Arria V GZ component is the same IP,
# but its family check refuses Stratix V at generation. Build a shadow of $QUARTUS ip/altera in $1
# (symlinks, so the component's relative `source ../../...` and file paths still resolve) holding
# a copy of the Arria V GZ component renamed back to altera_pcie_sv_hip_avmm for Stratix V.
# Use with qsys-script/qsys-generate --search-path="$1/altera_pcie/sv_hip/*,$".
set -euo pipefail
A=$(readlink -f "$QUARTUS_ROOTDIR/../ip/altera")
R=$1
rm -rf "$R"; mkdir -p "$R/altera_pcie/sv_hip"
for d in "$A"/*; do [ "$(basename "$d")" = altera_pcie ] || ln -s "$d" "$R/"; done
for d in "$A"/altera_pcie/*; do ln -s "$d" "$R/altera_pcie/"; done
for f in "$A"/altera_pcie/altera_pcie_avgz_hip_avmm/*; do ln -s "$f" "$R/altera_pcie/sv_hip/"; done
rm "$R/altera_pcie/sv_hip/altera_pcie_avgz_hip_avmm_hw.tcl"
sed -e 's/NAME altera_pcie_avgz_hip_avmm/NAME altera_pcie_sv_hip_avmm/' \
    -e 's/Arria V GZ Hard IP/Stratix V Hard IP/' \
    -e 's/SUPPORTED_DEVICE_FAMILIES {"Arria V GZ"}/SUPPORTED_DEVICE_FAMILIES {"Stratix V"}/' \
    "$A/altera_pcie/altera_pcie_avgz_hip_avmm/altera_pcie_avgz_hip_avmm_hw.tcl" \
    > "$R/altera_pcie/sv_hip/altera_pcie_sv_hip_avmm_hw.tcl"
grep -q 'SUPPORTED_DEVICE_FAMILIES {"Stratix V"}' "$R/altera_pcie/sv_hip/altera_pcie_sv_hip_avmm_hw.tcl"
