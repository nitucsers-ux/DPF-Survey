"""``dfbench`` command-line interface.

Examples
--------
Run the full reproducible demo benchmark (no downloads, CPU only)::

    python -m dfbench.cli benchmark --config configs/demo.yaml

Train + evaluate a single detector::

    python -m dfbench.cli train --config configs/spectral_logreg.yaml

List available components::

    python -m dfbench.cli list
"""
from __future__ import annotations

import argparse
import sys

from .utils import MODELS, DATASETS, FEATURES, RunConfig, get_logger

LOG = get_logger()


def _cmd_list(_: argparse.Namespace) -> int:
    print("datasets :", ", ".join(DATASETS.available()))
    print("models   :", ", ".join(MODELS.available()))
    print("features :", ", ".join(FEATURES.available()))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from .training import train_and_evaluate
    from .evaluation.report import save_json

    cfg = RunConfig.from_yaml(args.config)
    res = train_and_evaluate(
        seed=cfg.seed, dataset_cfg=cfg.dataset, model_cfg=cfg.model,
        train_cfg=cfg.train, eval_cfg=cfg.eval,
    )
    out = cfg.ensure_output_dir() / "single_run.json"
    save_json(res.as_dict(), out)
    print(f"intra-dataset AUC = {res.intra['auc']:.4f}  (saved {out})")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from .benchmark import run_benchmark

    cfg = RunConfig.from_yaml(args.config)
    run_benchmark(cfg)
    return 0


def _cmd_prevention(args: argparse.Namespace) -> int:
    from .benchmark import run_prevention_demo

    cfg = RunConfig.from_yaml(args.config) if args.config else None
    run_prevention_demo(cfg)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dfbench", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("list", help="list registered components")
    s.set_defaults(func=_cmd_list)

    s = sub.add_parser("train", help="train+evaluate one detector")
    s.add_argument("--config", required=True)
    s.set_defaults(func=_cmd_train)

    s = sub.add_parser("benchmark", help="run a multi-detector benchmark")
    s.add_argument("--config", required=True)
    s.set_defaults(func=_cmd_benchmark)

    s = sub.add_parser("prevention", help="run the prevention (proactive) demo")
    s.add_argument("--config", required=False, default=None)
    s.set_defaults(func=_cmd_prevention)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
