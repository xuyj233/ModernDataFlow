#!/usr/bin/env python
# Copyright 2026 Bizcompass Team

"""CLI entry point for the data construction pipeline."""

from __future__ import annotations

import argparse
import sys
import time

from src.pipeline import Pipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Data Construction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python run.py --config config/config.yaml\n"
            "  python run.py --config config/config.yaml --domains economics\n"
            "  python run.py --config config/config.yaml --resume\n"
            "  python run.py --config config/config.yaml --steps s5 s6 s7 s8\n"
            "  python run.py --config config/config.yaml --dry-run\n"
            "  python run.py --config config/config.yaml --status\n"
        ),
    )
    parser.add_argument("--config", required=True, help="Path to config.yaml.")
    parser.add_argument("--domains", nargs="+", default=None, metavar="DOMAIN",
                        help="Domain(s) to process. Default: all enabled.")
    parser.add_argument("--steps", nargs="+", default=None, metavar="STEP",
                        help="Step(s) to execute (e.g. s5 s6 s7 s8). Default: all.")
    parser.add_argument("--papers", nargs="+", default=None, metavar="PAPER",
                        help="Paper name(s) to process. Default: all.")
    parser.add_argument("--resume", action="store_true", default=False,
                        help="Skip papers whose output already exists.")
    parser.add_argument("--dry-run", action="store_true", default=False,
                        help="Validate config without making LLM calls.")
    parser.add_argument("--status", action="store_true", default=False,
                        help="Show pipeline progress and exit.")
    parser.add_argument("--estimate-cost", action="store_true", default=False,
                        help="Estimate API token usage and exit.")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    t0 = time.perf_counter()

    try:
        pipeline = Pipeline(args.config)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"ERROR: Failed to load config: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        if args.status:
            pipeline.show_status(domains=args.domains)
        elif args.estimate_cost:
            pipeline.estimate_cost(domains=args.domains, steps=args.steps)
        elif args.dry_run:
            pipeline.dry_run(domains=args.domains, steps=args.steps)
        else:
            results = pipeline.run(
                domains=args.domains, steps=args.steps,
                papers=args.papers, resume=args.resume,
            )
            elapsed = time.perf_counter() - t0
            total_ok = total_fail = 0
            for domain_res in results.values():
                for step_res in domain_res.values():
                    total_ok += sum(1 for v in step_res.values() if v)
                    total_fail += sum(1 for v in step_res.values() if not v)
            print(f"\nPipeline finished in {elapsed:.1f}s: "
                  f"{total_ok} succeeded, {total_fail} failed.")
            if total_fail > 0:
                sys.exit(1)

    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        sys.exit(130)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"ERROR: Unexpected error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
