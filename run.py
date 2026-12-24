"""Offline entry point for the fixed synthetic examples. No user data arguments."""
import sys
from pathlib import Path
import argparse
import json
import unittest

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    from tools.verify_release import inventory
    return inventory()


def example():
    import competition
    import synthetic_rehearsal as s
    from mechanism import geometry_rows, sweep
    from run_example import load_example
    from readout import best_nonzero, window_masses

    demo = s.example()
    check(demo == json.loads((ROOT / "example_result.json").read_text(encoding="utf8")),
          "Synthetic reference has changed")
    grid, _ = load_example()
    mass = window_masses(grid)
    check(mass == dict(sweep(grid)), "Different window sums")
    rows = geometry_rows()
    choices = {}
    for arm, objective in [("MAP", "mode"), ("WIN", "window")]:
        depth = best_nonzero(grid, objective)
        row, = [x for x in rows if x["offset"] == float(depth)]
        choices[arm] = {"offset_m": float(depth), "mass": float(mass[depth]),
                        "hit_at_0.50_m": row["hit"], "adjacent_error_m": row["length_sum"]}
    active = [x for x in demo["well_seeds"] if x["selected"]]
    check(len(active) == 3 and all(x["selected"] == 1 for x in active), "Allocation changed")
    result = {"scope": "synthetic arithmetic only", "figure_S7": choices,
              "matching_example_6_1": {k: {"local_hits": float(v[0]), "matched_hits": float(v[1]),
                                              "expected_F1": float(v[2])}
                                         for k, v in competition.example().items()},
              "paths_per_arm": len(demo["well_seeds"]),
              "edits_per_arm": demo["selected_sites_shared_by_all_arms"],
              "example_actions": [{i["arm"]: i["row"] for i in x["actions"]} for x in active]}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["verify", "demo", "test", "trace", "sites",
                                       "implementation", "forward", "tolerance",
                                       "whole-well", "well-check", "well-report"])
    args = p.parse_args()
    summary = verify()
    if args.command == "test":
        suite = unittest.defaultTestLoader.discover(str(ROOT), pattern="test_*.py")
        check(suite.countTestCases() == 34, "Unexpected test inventory")
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if args.command == "trace":
        from synthetic_rehearsal import example as trace
        summary = trace()
    if args.command == "demo":
        summary = example()
    if args.command == "sites":
        import site_example
        summary = site_example.example()
    if args.command == "tolerance":
        from cross_tolerance import example as tolerance_example
        summary = tolerance_example()
    if args.command in ("forward", "whole-well", "well-check", "well-report"):
        try:
            import torch
            if args.command == "forward":
                from forward_example import exercise
            else:
                from whole_well import exercise
        except ModuleNotFoundError as exc:
            raise SystemExit("Missing dependency " + str(exc.name) +
                             ". Install requirements-forward.txt in the optional environment.") from exc
        torch.set_num_threads(1)
        if args.command == "well-check":
            import well_checks
            suite = unittest.defaultTestLoader.loadTestsFromModule(well_checks)
            check(suite.countTestCases() == 11, "Unexpected whole-well test inventory")
            return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
        summary = exercise()
        if args.command == "well-report":
            from well_report import html
            print(html(summary))
            return 0
    if args.command == "implementation":
        try:
            from numerical_check import exercise
        except ModuleNotFoundError as exc:
            raise SystemExit("Optional implementation check requires NumPy and SciPy. See README.md.") from exc
        summary = exercise()
    print(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as error:
        raise SystemExit("STOP " + str(error))
