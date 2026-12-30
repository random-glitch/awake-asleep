#!/bin/bash
# Fit + timing of the ternary engine at design-A size (dev desktop, Quartus 25.1std).
set -euo pipefail
cd "$(dirname "$0")"
export PATH="${QUARTUS_ROOTDIR:+${QUARTUS_ROOTDIR}/bin:${QUARTUS_ROOTDIR}/sopc_builder/bin:}$PATH"
mkdir -p ${AA_BUILD_DIR:-./build/hw}/tmv_fit
quartus_sh --flow compile tmv_fit -c tmv_fit
