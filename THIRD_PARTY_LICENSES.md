# Third-Party Credits and External Prerequisites

All SystemVerilog RTL (`hw/rtl/`), testbenches (`hw/sim/`), C PCIe/DMA host runtime (`hw/board/aa_pcie.c`, `aa_multi.c`), and Python training/integer-reference/sleep code (`aa/`) in this repository are original and licensed under the MIT License.

## External Build Prerequisites (Not Redistributed Here)

- **Storey Peak Platform Designer DDR3 EMIF reference (`system.qsys`):** Board-tuned DDR3-1600/1333 EMIF parameters originate from [ruurdk/pp-sp-reference-design](https://github.com/ruurdk/pp-sp-reference-design) (fork of Jan Marjanovic's OTMA bring-up). Provide your own local checkout via `REF_QSYS`.
- **Storey Peak second PCIe HIP workaround:** Enabling the Stratix V right-side PCIe hard IP (`pcie1`) in Quartus Standard requires an external device-DB shim documented by [ruurdk](https://github.com/ruurdk) (not redistributed here).
- **FT232H JTAG driver (`libjtag_hw_otma.so`):** Built separately from [j-marjanovic/jtag-quartus-ft232h](https://github.com/j-marjanovic/jtag-quartus-ft232h) (GPL-3.0).
- **Host PCIe AER/SERR masking & DDR3 characterisation:** See companion repository [storey-ddr3](https://github.com/random-glitch/storey-ddr3).
- **Public datasets referenced by training scripts:** FineWeb-Edu (ODC-By), `codeparrot/github-code-clean` (permissive licenses filtered in `aa/prep_code.py`), GSM8K (MIT), ToolACE / Glaive FC v2 (Apache-2.0), When2Call (CC-BY-4.0). No datasets or trained weights are stored in this repository.
