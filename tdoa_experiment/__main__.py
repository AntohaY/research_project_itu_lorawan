"""Command-line entry point; no installation or LoRaFlexSim import is needed."""

import argparse
from pathlib import Path

from .experiment import ExperimentConfig, run_experiment


def _positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description="Conditional four-gateway TDoA baseline experiment.")
    parser.add_argument("--out", type=Path, default=None, help="output directory (also used for resumption)")
    parser.add_argument("--smoke", action="store_true", help="use 2 exploratory / 4 final attempts; not research evidence")
    parser.add_argument("--chunk-size", type=_positive_int, default=128, help="attempts per atomic checkpoint (default: 128)")
    parser.add_argument("--max-chunks", type=_positive_int, default=None,
                        help="pause after this many new checkpoints; rerun the same command to resume")
    args = parser.parse_args(argv)
    profile = "smoke" if args.smoke else "research"
    out = args.out or Path("tdoa_experiment") / "results" / profile
    config = ExperimentConfig(chunk_size=args.chunk_size, profile=profile,
                              **(dict(exploration_attempts=2, final_attempts=4) if args.smoke else {}))
    print("SMOKE RUN: pipeline validation only; no research conclusions." if args.smoke else
          "RESEARCH RUN: 1,000 exploratory and 10,000 final attempts per setting.", flush=True)
    print(f"Output/resume directory: {out.resolve()}", flush=True)
    try:
        complete = run_experiment(out, config, max_chunks=args.max_chunks)
    except KeyboardInterrupt:
        print("Interrupted. Completed checkpoints are preserved; rerun with the same configuration.", flush=True)
        return 130
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print("Complete. See final/summary.csv and tested_settings.json." if complete else
          "Paused at the checkpoint budget. Rerun with the same configuration to resume.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
