"""Compare default-width FPGA cluster dots with the Python block-FP8 model."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile

from map_rtl_fpga import CLUSTER_DEPENDENCIES

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mercury_sim.compute_isa import BLOCK, decode_fp8, mma_fp8_blk_mercury

GROUP_COUNTS = (1, 2, 3, 4, 1, 2, 5, 32)


def _float_bits(value: float) -> int:
    return int.from_bytes(struct.pack(">f", value), "big")


def _write_cases(path: Path) -> None:
    rng = random.Random(10373)
    finite = {
        fmt: [code for code in range(256) if math.isfinite(decode_fp8(code, fmt))]
        for fmt in ("e4m3", "e5m2")
    }
    with path.open("w", encoding="ascii") as stream:
        print(len(GROUP_COUNTS), file=stream)
        for index, groups in enumerate(GROUP_COUNTS):
            size = groups * BLOCK
            a_mode = index & 1
            b_mode = (index >> 1) & 1
            a_format = "e5m2" if a_mode else "e4m3"
            b_format = "e5m2" if b_mode else "e4m3"
            a = bytes(rng.choices(finite[a_format], k=size))
            b = bytes(rng.choices(finite[b_format], k=size))
            scale_a = [rng.uniform(0.001, 16) for _ in range(groups)]
            scale_b = [rng.uniform(0.001, 16) for _ in range(groups)]
            expected, = mma_fp8_blk_mercury(
                a, scale_a, b, scale_b, 1, 1, size, a_format=a_format, b_format=b_format,
            )
            # Alternate ordinary and exact-end-of-memory reads. The later
            # commands also alias their destination with a consumed operand.
            source = (1 << 14) - groups * (BLOCK + 2) if a_mode else 503
            destination = source - 1 if index < 4 else source + 2
            print(source, destination, groups, a_mode, b_mode, f"{_float_bits(expected):08x}", file=stream)
            for group, (sa, sb) in enumerate(zip(scale_a, scale_b)):
                print(f"{_float_bits(sa):08x}\n{_float_bits(sb):08x}", file=stream)
                for term in range(group * BLOCK, (group + 1) * BLOCK):
                    word = (rng.randrange(1 << 16) << 16) | (b[term] << 8) | a[term]
                    print(f"{word:08x}", file=stream)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    iverilog = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    if not iverilog or not vvp:
        parser.error("Install Icarus Verilog and add both iverilog and vvp to PATH")

    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    env = {**os.environ, "TMPDIR": str(build), "TMP": str(build), "TEMP": str(build)}
    with tempfile.TemporaryDirectory(prefix="cluster-oracle-", dir=build) as folder:
        vectors = Path(folder) / "vectors.txt"
        relative_vectors = vectors.relative_to(ROOT).as_posix()
        simulation = (Path(folder).relative_to(ROOT) / "oracle.vvp").as_posix()
        _write_cases(vectors)
        sources = [f"rtl/{module}.sv" for module in (*CLUSTER_DEPENDENCIES, "mercury_fpga_cluster")]
        top = "fpga_cluster_oracle_tb"
        subprocess.run(
            [iverilog, "-g2012", "-s", top, "-o", simulation, *sources, f"tests/rtl/{top}.sv"],
            cwd=ROOT, env=env, check=True, timeout=60,
        )
        subprocess.run([vvp, "-i", simulation, f"+vectors={relative_vectors}"],
                       cwd=ROOT, env=env, check=True, timeout=60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
