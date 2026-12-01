"""Fit water couplings to a QM/MM surface. Two free-energy targets are refused."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("ptp1b_multistate/water_reference.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ptp1b_multistate/runs/water/calibration.json"),
    )
    arguments = parser.parse_args()
    report = protocol.fit_water_calibration(arguments.reference, arguments.output)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
