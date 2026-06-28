#!/usr/bin/env python3
"""Reproduce every benchmark number and figure in ``results/``.

Thin wrapper over ``dfbench.benchmark.run_benchmark`` so the whole study can be
regenerated with a single command and a single config::

    python scripts/run_benchmark.py --config configs/demo.yaml

Point ``--config`` at ``configs/faceforensics_xception.yaml`` (after extracting
faces and installing the ``[deep]`` extra) to run the real-dataset study.
"""
from __future__ import annotations

import argparse

from dfbench.benchmark import run_benchmark
from dfbench.utils import RunConfig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/demo.yaml")
    args = ap.parse_args()
    run_benchmark(RunConfig.from_yaml(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
