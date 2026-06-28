#!/usr/bin/env python3
"""Reproduce the proactive-defence (prevention) demonstration.

Runs the semi-fragile watermark authentication/localization experiment and the
adversarial-disruption experiment, writing ``results/prevention.json``::

    python scripts/run_prevention.py --config configs/demo.yaml
"""
from __future__ import annotations

import argparse

from dfbench.benchmark import run_prevention_demo
from dfbench.utils import RunConfig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/demo.yaml")
    args = ap.parse_args()
    cfg = RunConfig.from_yaml(args.config) if args.config else None
    run_prevention_demo(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
