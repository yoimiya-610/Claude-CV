"""Command line interface."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .config import ConfigError, load_config


def _add_common(p):
    p.add_argument("-c", "--config", help="user YAML layered on top of the packaged defaults")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="a.b.c=value", help="override one configuration value (repeatable)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fc-peak-tracking", description=__doc__)
    ap.add_argument("--version", action="version", version=f"PG-RPT {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="analyse a manifest of CV samples")
    run.add_argument("-m", "--manifest", required=True)
    run.add_argument("-o", "--out", required=True)
    run.add_argument("--no-figures", action="store_true")
    _add_common(run)

    val = sub.add_parser("validate-config", help="validate a configuration file")
    _add_common(val)

    pdf = sub.add_parser("inspect-pdf", help="list candidate curves and axis calibration of a PDF")
    pdf.add_argument("pdf")
    pdf.add_argument("--pages", nargs="*", type=int, default=None)
    pdf.add_argument("--min-points", type=int, default=50)
    pdf.add_argument("-o", "--out", help="write the report as JSON")

    demo = sub.add_parser("demo", help="generate a synthetic dataset and run the full pipeline")
    demo.add_argument("-o", "--out", default="demo_output")
    _add_common(demo)

    args = ap.parse_args(argv)
    try:
        if args.cmd == "validate-config":
            cfg = load_config(args.config, args.overrides)
            print(f"configuration valid: hash {cfg.hash}")
            print(f"sources: {', '.join(cfg.sources)}")
            return 0
        if args.cmd == "inspect-pdf":
            from .io.pdf_vector import inspect_pdf
            rep = inspect_pdf(args.pdf, args.pages, args.min_points)
            text = json.dumps(rep, indent=2)
            if args.out:
                Path(args.out).write_text(text, encoding="utf-8")
                print(f"wrote {args.out}")
            else:
                print(text)
            return 0
        if args.cmd == "run":
            cfg = load_config(args.config, args.overrides)
            from .batch import run_batch
            res = run_batch(args.manifest, cfg, args.out, write_figures=not args.no_figures,
                            progress=lambda sid: print(f"  analysed {sid}", file=sys.stderr))
            print(f"{res['n_samples']} sample(s): " +
                  ", ".join(f"{k}={v}" for k, v in sorted(res["status_counts"].items())))
            for key, value in res["paths"].items():
                if key == "figures":
                    print(f"figures: {len(value)} file(s)")
                else:
                    print(f"{key}: {value}")
            return 0
        if args.cmd == "demo":
            cfg = load_config(args.config, args.overrides)
            from .demo import build_demo
            return build_demo(args.out, cfg)
    except ConfigError as exc:
        print(f"configuration error:\n{exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 1
