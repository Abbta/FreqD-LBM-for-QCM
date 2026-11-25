"""Command line: ``freqdlbm config.json`` (or ``python -m freqdlbm config.json``)."""

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .simulation import run


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one FreqD-LBM simulation from a JSON configuration")
    parser.add_argument("config", type=Path, help="path to the JSON configuration file")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))
    record = run(config, log=lambda message: print(message, flush=True))
    return 0 if record["ProblemFlag"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
