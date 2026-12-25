"""Time the physics loop, including contacts and pose capture, without publishing a revision."""

import argparse
import json
import statistics
from pathlib import Path

import mujoco as mj

from agent3d.factory_drives import STOPS
from agent3d.factory_physics import simulate

if __package__:
    from .factory_contacts import prepare
else:
    from factory_contacts import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    doc = prepare()
    trials = {}
    cases = {
        "nominal": {},
        "coarse": {"substeps": 12},
        "fine": {"substeps": 48},
        "drag_25": {"drag": 25},
        "drag_70": {"drag": 70},
        **{f"stop_{name}": {"obstacle": name} for name in STOPS},
    }
    for name, options in cases.items():
        times = []
        for _ in range(3 if name == "nominal" else 1):
            _, report = simulate(doc, **options)
            times.append(report["seconds"])
        report.pop("frame_peak_N")
        seconds = statistics.median(times)
        duration = report["steps"] / report["hz"]
        report.update(
            settings=options,
            samples_s=times,
            seconds=seconds,
            simulated_s=duration,
            realtime_factor=duration / seconds,
        )
        trials[name] = report
        outcome = report["stall"]["drive"] if report["stall"] else report["passed"]
        print(f"{name:16} {duration:6.2f} s in {seconds:.3f} s  {duration / seconds:5.1f}x  {outcome}")
    args.output.write_text(json.dumps({"mujoco": mj.__version__, "trials": trials}, indent=2) + "\n")


if __name__ == "__main__":
    main()
