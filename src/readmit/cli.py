"""Command-line entry point: ``readmit run-all``."""

from __future__ import annotations

import argparse
import json


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="readmit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run-all", help="train, calibrate, evaluate and audit; write results")
    r.add_argument("--data-dir", default="data/raw")
    r.add_argument("--out-dir", default="docs/results")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--n-boot", type=int, default=500)
    r.add_argument("--threshold", type=float, default=0.15)
    r.add_argument("--synthetic", action="store_true",
                   help="run on a small synthetic table (smoke test; numbers are meaningless)")
    e = sub.add_parser("experiment", help="bounded AUROC experiment (history, diagnoses, Optuna)")
    e.add_argument("--data-dir", default="data/raw")
    e.add_argument("--out-dir", default="docs/results")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--n-trials", type=int, default=50)
    e.add_argument("--n-boot", type=int, default=500)
    e.add_argument("--synthetic", action="store_true")
    for name, helptext, boot in (
        ("shift", "deployment-style holdouts (later encounters, leave one group out)", 200),
        ("challenger", "sequence features and LightGBM with native categoricals vs XGBoost", 500),
    ):
        c = sub.add_parser(name, help=helptext)
        c.add_argument("--data-dir", default="data/raw")
        c.add_argument("--out-dir", default="docs/results")
        c.add_argument("--seed", type=int, default=0)
        c.add_argument("--n-boot", type=int, default=boot)
        c.add_argument("--n-jobs", type=int, default=4)
        c.add_argument("--synthetic", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd in ("shift", "challenger"):
        from pathlib import Path

        from .data import clean, load_raw

        if args.synthetic:
            from .synthetic import make_synthetic

            raw = make_synthetic(4000, seed=args.seed)
        else:
            raw = load_raw(args.data_dir)
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        if args.cmd == "shift":
            from .shift import run_shift

            res = run_shift(clean(raw), seed=args.seed, n_boot=args.n_boot, n_jobs=args.n_jobs,
                            fast=args.synthetic)
            for h in res["holdouts"]:
                print(h["name"], round(h["auroc"], 4), round(h["cal_slope"], 3),
                      round(h["cal_in_the_large"], 3))
        else:
            from .challenger import run_challengers

            res = run_challengers(clean(raw), seed=args.seed, n_boot=args.n_boot,
                                  n_jobs=args.n_jobs, fast=args.synthetic)
            for name, row in res["models"].items():
                print(name, {k: v for k, v in row.items() if k.endswith("auroc")})
        from .metrics import json_safe

        (out / f"{args.cmd}.json").write_text(json.dumps(json_safe(res), indent=2))

    if args.cmd == "experiment":
        from .experiment import main_experiment

        raw = None
        if args.synthetic:
            from .synthetic import make_synthetic

            raw = make_synthetic(3000, seed=args.seed)
        res = main_experiment(args.data_dir, args.out_dir, seed=args.seed,
                              n_trials=args.n_trials, n_boot=args.n_boot, raw=raw,
                              fast=args.synthetic)
        for s in res["steps"]:
            print(s["step"], {k: round(v, 4) for k, v in s["auroc"].items()}, "kept" if s["kept"]
                  else "dropped", s.get("test_auroc_diff_vs_original", ""))

    if args.cmd == "run-all":
        from .pipeline import run_all

        raw = None
        if args.synthetic:
            from .synthetic import make_synthetic

            raw = make_synthetic(4000, seed=args.seed)
        m = run_all(args.data_dir, args.out_dir, seed=args.seed, n_boot=args.n_boot,
                    threshold=args.threshold, fast=args.synthetic, raw=raw)
        head = m["test_metrics"][m["selected_model"]][m["headline_calibrator"]]
        print(json.dumps({"selected_model": m["selected_model"],
                          "auroc": head["auroc"], "ece": head["ece"], "brier": head["brier"]},
                         indent=2))


if __name__ == "__main__":
    main()
