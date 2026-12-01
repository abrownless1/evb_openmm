"""Sample the four-state enzyme reaction. Do not fit couplings here."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    protocol.add_run_arguments(parser, Path("ptp1b_multistate/runs/enzyme"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    if arguments.smoke:
        arguments.windows_per_edge = 3
        arguments.pre_equilibration_steps = 20
        arguments.equilibration_steps = 10
        arguments.samples_per_window = 1
        arguments.sample_interval = 5
    if arguments.check:
        report = protocol.check_mapping("enzyme", arguments.platform, arguments.charges)
    else:
        report = protocol.run_mapping("enzyme", arguments)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
