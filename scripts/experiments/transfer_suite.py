#!/usr/bin/env python3
"""Run a prepared local multi-dataset transfer suite through experiment-job.py."""

import argparse
from mlx.modes.object_detection.transfer_suite import RunTransferSuite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    RunTransferSuite(args.config, resume=args.resume).execute()


if __name__ == "__main__":
    main()
