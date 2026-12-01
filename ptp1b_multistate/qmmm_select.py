"""Choose water frames for an external QM/MM calculation."""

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
        default=Path("ptp1b_multistate/runs/water/samples.npz"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ptp1b_multistate/runs/water/qmmm_requests.json"),
    )
    parser.add_argument("--frames", type=int, default=24)
    arguments = parser.parse_args()
    report = protocol.select_qmmm_frames(
        arguments.samples, arguments.output, arguments.frames
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
