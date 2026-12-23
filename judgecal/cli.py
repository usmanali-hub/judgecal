"""Command line: `python -m judgecal demo` and
`python -m judgecal evaluate scores.csv [--calibrate]`."""

from __future__ import annotations

import argparse
import json
import sys

from .data import DEFAULT_N, DEFAULT_SEED, JUDGES, generate_dataset, judge_records
from .report import calibration_experiment, evaluate, load_records, render_markdown


def _emit(payload: dict, fmt: str, out: str | None, title: str) -> None:
    if fmt == "json":
        text = json.dumps(payload, indent=2) + "\n"
    elif "judges" in payload:  # demo: one markdown section per judge
        text = "\n".join(
            render_markdown(rep, title=f"{title}: {name}")
            for name, rep in payload["judges"].items()
        )
    else:
        text = render_markdown(payload, title=title)
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {out}")
    else:
        sys.stdout.write(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="judgecal",
        description="Calibrate LLM-judge scores against human scores.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the seeded synthetic four-judge demo")
    demo.add_argument("--n", type=int, default=DEFAULT_N)
    demo.add_argument("--seed", type=int, default=DEFAULT_SEED)
    demo.add_argument("--format", choices=("md", "json"), default="md")
    demo.add_argument("--out", default=None)

    ev = sub.add_parser(
        "evaluate", help="evaluate a CSV/JSONL of human,judge[,confidence,length,position]"
    )
    ev.add_argument("path")
    ev.add_argument("--calibrate", action="store_true",
                    help="also fit calibrators on a train split, report held out")
    ev.add_argument("--pass-at", type=float, default=4.0)
    ev.add_argument("--format", choices=("md", "json"), default="md")
    ev.add_argument("--out", default=None)

    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            items = generate_dataset(n=args.n, seed=args.seed)
            payload = {
                "synthetic": True,
                "note": "Seeded synthetic data with simulated judges; no real LLM calls.",
                "n": args.n,
                "seed": args.seed,
                "judges": {},
            }
            for name in JUDGES:
                records = judge_records(items, name)
                report = evaluate(records)
                report["calibration"] = calibration_experiment(records)
                payload["judges"][name] = report
            _emit(payload, args.format, args.out, "judgecal demo (synthetic)")
        else:
            records = load_records(args.path)
            report = evaluate(records)
            if args.calibrate:
                if len(records) < 10:
                    raise ValueError("--calibrate needs at least 10 records")
                report["calibration"] = calibration_experiment(
                    records, pass_at=args.pass_at
                )
            _emit(report, args.format, args.out, f"Judge calibration: {args.path}")
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
