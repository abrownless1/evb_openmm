"""Apply the water calibration to enzyme samples without refitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples",
        type=Path,
        default=Path("ptp1b_multistate/runs/enzyme/samples.npz"),
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("ptp1b_multistate/runs/water/calibration.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ptp1b_multistate/runs/enzyme/prediction.json"),
    )
    arguments = parser.parse_args()
    report = protocol.predict_from_samples(
        arguments.samples, arguments.calibration, arguments.output
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
