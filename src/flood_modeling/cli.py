"""Command line: run scenario files.

    flood-sim scenario.json [more.json ...]            # results go to each scenario's output.dir
    flood-sim scenario.json -o results/run1            # override the output folder (one scenario)
    flood-sim scenario.json --check                    # only validate and prepare, no simulation
    python -m flood_modeling scenario.json             # same without the installed command

Format of the scenario file: docs/scenario_format.md
"""
import argparse
import json
import sys
from pathlib import Path


def _show(path):
    """Path for messages: relative to the current folder if possible."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(Path.cwd()))
    except ValueError:
        return str(p)


def main(argv=None):
    from .scenario import Scenario, prepare, simulate

    p = argparse.ArgumentParser(prog="flood-sim", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scenarios", nargs="+", help="scenario JSON files")
    p.add_argument("-o", "--out", help="output folder (only with a single scenario)")
    p.add_argument("--backend", choices=["auto", "gpu", "cpu"], help="override simulation.backend")
    p.add_argument("--check", action="store_true", help="validate and prepare only, print the setup")
    p.add_argument("--no-export", action="store_true", help="run, print the summary, write no files")
    a = p.parse_args(argv)
    if a.out and len(a.scenarios) > 1:
        sys.exit("-o works with a single scenario; use output.dir in the files for several")
    try:
        scs = [Scenario.from_json(f) for f in a.scenarios]
    except (ValueError, KeyError, json.JSONDecodeError) as e:
        sys.exit(f"invalid scenario: {e}")
    for sc in scs:
        if a.backend:
            sc.simulation["backend"] = a.backend
    if a.check:
        for sc in scs:
            pr = prepare(sc)
            print(f"{sc.name}: grid {pr.z.shape}, dx {pr.profile['dx']} m, " + json.dumps(pr.info, ensure_ascii=False))
        return
    results = simulate(scs)
    for sc, res in zip(scs, results):
        print(f"{sc.name}: " + json.dumps(res.summary(), ensure_ascii=False))
        if not a.no_export:
            if a.out or sc.output.get("dir"):
                res.export(a.out)
                print(f"  -> {_show(a.out or sc.path(sc.output['dir']))}")
            else:
                print('  (no output.dir in the scenario and no -o: nothing written)')


if __name__ == "__main__":
    main()
