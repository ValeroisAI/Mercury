"""Simulate the FPGA cluster end to end with Icarus Verilog.

Cases:
  micro  tests/rtl/fpga_cluster_tb.sv. An independent, handshake-driven script
         at ADDR_BITS=6, BANKS=4, GROUP_TERMS=2: exact FP32 answers, byte
         masks, held read responses, token wait/stale, invalid and wrapping
         spans, reset flushing control but not SRAM, back-to-back commands.
  board  tests/rtl/fpga_cluster_board_tb.sv (default-size board self-test,
         including negative checks); prints the elapsed cycle count.

Run:  python scripts/check_fpga_cluster_rtl.py [--case micro|board]
Icarus is taken from PATH.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from map_rtl_fpga import CLUSTER_DEPENDENCIES

_ROOT = Path(__file__).resolve().parents[1]
_CLUSTER = tuple(f"rtl/{module}.sv" for module in (*CLUSTER_DEPENDENCIES, "mercury_fpga_cluster"))
_CASES = {
    "micro": ("fpga_cluster_sim_top", (*_CLUSTER, "tests/rtl/fpga_cluster_tb.sv"),
              ("-DFPGA_CLUSTER_SIM", "-DLAST_CYCLE=2000")),
    "board": ("fpga_cluster_board_tb", (*_CLUSTER, "rtl/mercury_fpga_cluster_board_test.sv",
                                        "tests/rtl/fpga_cluster_board_tb.sv"), ()),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=_CASES, help="Run only the selected case.")
    args = parser.parse_args()
    iverilog, vvp = shutil.which("iverilog"), shutil.which("vvp")
    if not iverilog or not vvp:
        parser.error("Install Icarus Verilog and add iverilog and vvp to PATH")
    build = _ROOT / "build"
    build.mkdir(exist_ok=True)
    env = {**os.environ, "TMPDIR": str(build), "TMP": str(build), "TEMP": str(build)}
    with tempfile.TemporaryDirectory(prefix="cluster-sim-", dir=build) as folder:
        for case in (args.case,) if args.case else _CASES:
            top, sources, defines = _CASES[case]
            simulation = (Path(folder).relative_to(_ROOT) / f"{case}.vvp").as_posix()
            compile_cmd = [iverilog, "-g2012", *defines, "-s", top, "-o", simulation, *sources]
            code = subprocess.run(compile_cmd, cwd=_ROOT, env=env, check=False).returncode
            if code:
                return code
            print(f"[{case}]", flush=True)
            code = subprocess.run([vvp, "-i", simulation], cwd=_ROOT, env=env, check=False).returncode
            if code:
                return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
