# Scalar FPGA compute cluster

The [scalar cluster](../../rtl/mercury_fpga_cluster.sv) executes one grouped FP8 dot product at a time from 64 KiB of synchronous banked block RAM. Its host interface loads operands and reads the result. A completion token becomes ready after the final write enters RAM.

| Check | Result |
| --- | --- |
| Default-width bit parity | Eight dots matched `mma_fp8_blk_mercury` bit for bit with 6,400 finite FP8 pairs, all four E4M3FN/E5M2 combinations, and K from 128 to 4,096. Inputs included spans ending at the last memory word and destinations inside a consumed source record. |
| Host and token protocol | The reduced configuration passed the masked-write, held-response, invalid-span, saturated-token, and reset checks. |
| Board self-test in simulation | Loaded two 128-term groups and read back `0x43000000` (128.0). It latched `done=1, pass=1` at cycle 1,593 after reset release, versus 1,847 with a separate cycle for handing off each prefetched term. Injected read corruption and a missing grant produced `pass=0`. |
| UltraScale+ primitive mapping | The cluster mapped to 3,046 LUTs, 1,064 FFs, 3 DSP48E2s, and 16 RAMB36E2s. The self-test top mapped to 2,886 LUTs, 1,084 FFs, 2 DSP48E2s, and 16 RAMB36E2s. [Mapping details](./fpga-mapping.md) |

The cycle counts come from Icarus RTL simulation. Vivado placement, routing, and physical board execution are open.

## Reproduce

Run from the repository root with `iverilog` and `vvp` on PATH.

```sh
python scripts/check_fpga_cluster_rtl.py
python scripts/check_fpga_cluster_oracle.py
python scripts/map_rtl_fpga.py --block mercury_fpga_cluster --block mercury_fpga_cluster_board_test
```

The [RTL regression](../../scripts/check_rtl.py) also includes the cluster checks under `--simulation` and primitive mapping under `--fpga`. The [board self-test](../../rtl/mercury_fpga_cluster_board_test.sv) uses the same host and command channels as an external controller.

## Host and memory contract

| Setting | Default and requirements |
| --- | --- |
| `ADDR_BITS` | 14 word address bits for 16,384 × 32-bit words. Must exceed `$clog2(BANKS)`. |
| `BANKS` | Four banks. Must be a power of two and at least two. |
| `GROUP_TERMS` | 128 packed pairs per group. Must be positive. |

Use a single clock and active-high synchronous reset. The host and compute engine share the [BRAM bridge](./sram-bram-validation.md). Both access the same linear address space. In the default four-bank configuration, the bridge uses `bank = addr[1:0] ^ addr[3:2] ^ addr[6:5]` and `row = addr[13:2]`.

- **Host memory.** A request transfers when `host_valid && host_ready`. Hold the address, operation, and payload stable until transfer, and drive `host_valid` independently of `host_ready`. The bridge applies one byte per active bit of `host_wstrb` on a write. On a read, `host_resp_valid` and `host_rdata` hold until `host_resp_ready`.
- **Command.** Sample `cmd_error` and, for an accepted command, `cmd_token` on `cmd_valid && cmd_ready`. Invalid commands have zero groups or exceed the memory bound `cmd_src + cmd_groups * (GROUP_TERMS + 2) <= 2^ADDR_BITS`. These commands report an error without allocating a token, even when all four token slots are occupied. Keep the command fields stable while waiting.
- **Wait.** A pending token reports neither `wait_ready` nor `wait_stale`. A matching completed token transfers and retires when `wait_valid && wait_ready`. A free slot or generation mismatch asserts `wait_stale`. Each slot has a three-bit generation, so host software must discard retired tokens before generation wrap.
- **Visibility.** The result commits on the rising edge where the BRAM bridge grants the engine's destination write. The scoreboard records completion on that edge, and the host can use the completed token or issue a read of the result on a subsequent edge. The host must preserve input words until the engine consumes them and coordinate access to the destination. Within a single command the destination can overlap the source because the engine reads every operand before writing.
- **Reset.** Reset flushes in-flight arithmetic, host responses, bank read tracking, and all token allocations and generations. Completed SRAM writes persist. Initialize source words before submitting work and discard all pre-reset tokens.

A group starts at `cmd_src + group_index * (GROUP_TERMS + 2)`.

| Word offset | Contents |
| --- | --- |
| 0 | Binary32 `scale_a` |
| 1 | Binary32 `scale_b` |
| 2 through `GROUP_TERMS + 1` | `a[7:0]` in bits 7:0, `b[7:0]` in bits 15:8. The engine ignores bits 31:16. |

Each format flag selects E5M2 when set and E4M3FN when clear. The engine starts each group sum at +0 and rounds each addition to binary32 in input order. A six-stage FMA first computes the rounded scale product with a matching-sign zero addend. It then applies that scale product to the group sum and fuses the result with the running accumulator. The next operand read overlaps the four-stage addition and can transfer on the same edge as the previous sum retires. A full-word store writes the final accumulator to `cmd_dst`.

## Physical bring-up

Use the exact target part for an out-of-context Vivado build. For example, the following command requests a 10 ns internal clock. Run the same flow with `mercury_fpga_cluster_board_test` to route the self-test top.

```sh
vivado -mode batch -source scripts/route_sram_bram.tcl -tclargs PART 10.0 build/cluster-route mercury_fpga_cluster
```

The script emits routed utilization, route status, timing reports, and a checkpoint. It checks internal setup and hold slack. Board I/O timing requires the selected board's clock and I/O constraints. [AMD Vivado timing constraints](https://docs.amd.com/r/2022.1-English/ug903-vivado-using-constraints/Timing-Constraints)

The board self-test needs four connections. Route a board clock and synchronous reset to `clk` and `rst`, and observe `done` and `pass` via LEDs or a debug core. Add the pin assignments, clock and reset conditioning, and I/O standards for the selected board before generating a bitstream. Vivado and a target FPGA board were unavailable in the validation environment.

Executing compiled `Xmer*` kernels on hardware still requires tiled SCC control, host transport, and memory interfaces. The N4P implementation and board signoff have separate [readiness gates](./silicon-readiness.md).
