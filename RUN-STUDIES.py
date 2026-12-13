#!/usr/bin/env python
"""Run the two studies of the project from start to end.

    python RUN-STUDIES.py                    # SPATIAL-STUDY.ipynb, then TEMPORAL-STUDY.ipynb (several hours on a CPU)
    python RUN-STUDIES.py --smoke            # quick check that everything runs (a few minutes per notebook)
    python RUN-STUDIES.py --only temporal    # one study only (spatial | temporal)
    python RUN-STUDIES.py --set N_REPEATS=3 --set "RUN_METHODS=['pdp']"   # change parameters of this run only

Each notebook runs in its own Jupyter kernel from the project folder, cell by cell, with progress printed here. The notebooks
in the project folder are not modified: the executed copies (with their printed outputs) are saved to data/private/runs/,
which is never committed, because printed outputs come from the confidential data. The non-confidential results are written
by the notebooks themselves to results/spatial/, results/temporal/, figures/spatial/ and figures/temporal/.

Parameters given with --set (and --smoke, --data) are written into a cell inserted right after the cell tagged "parameters",
so they override the defaults of this run only. Requires: jupyter (nbclient, nbformat, ipykernel) and the packages of the notebooks
(numpy, pandas, scipy, matplotlib, scikit-learn, torch). Works with Python 3.8 or later.
"""
import argparse
import ast
import importlib
import os
import re
import sys
import time
from typing import Dict, List, Optional

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
STUDIES = {
    "spatial": "SPATIAL-STUDY.ipynb",
    "temporal": "TEMPORAL-STUDY.ipynb",
}
RUNS_DIR = os.path.join("data", "private", "runs")
REQUIRED_PACKAGES = ["nbformat", "nbclient", "ipykernel", "numpy", "pandas", "scipy", "matplotlib", "sklearn", "torch"]


def fmt_seconds(s: float) -> str:
    s = int(round(s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}h{m:02d}m{sec:02d}s" if h else (f"{m}m{sec:02d}s" if m else f"{sec}s")


def parse_value(text: str):
    """A Python literal if it is one (3, 0.5, True, None, [0.1, 1.0], 'pdp'), otherwise the text as a string."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def parse_settings(items: List[str]) -> Dict[str, object]:
    settings = {}
    for item in items:
        if "=" not in item:
            sys.exit(f"--set expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key.isidentifier():
            sys.exit(f"--set: {key!r} is not a parameter name")
        settings[key] = parse_value(value.strip())
    return settings


def check_packages() -> None:
    missing = []
    for name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        names = ["scikit-learn" if m == "sklearn" else m for m in missing]
        sys.exit("Missing packages: " + ", ".join(names) + "\nInstall them, e.g.  pip install " + " ".join(names))


def parameter_cell_index(nb) -> int:
    hits = [i for i, c in enumerate(nb.cells) if c.cell_type == "code" and "parameters" in c.metadata.get("tags", [])]
    if len(hits) != 1:
        raise RuntimeError("the notebook needs exactly one code cell tagged 'parameters'")
    return hits[0]


def parameter_defaults(cell_source: str) -> Dict[str, object]:
    """Names assigned in the parameter cell, with their literal values where they are literals."""
    defaults = {}
    for node in ast.parse(cell_source).body:
        if isinstance(node, ast.Assign):
            targets = node.targets[0].elts if isinstance(node.targets[0], ast.Tuple) else node.targets
            for k, target in enumerate(targets):
                if isinstance(target, ast.Name):
                    value = node.value.elts[k] if isinstance(node.value, ast.Tuple) and len(targets) > 1 else node.value
                    try:
                        defaults[target.id] = ast.literal_eval(value)
                    except ValueError:
                        defaults[target.id] = None
    return defaults


def inject_parameters(nb, settings: Dict[str, object], study: str) -> Dict[str, object]:
    """Insert a cell with the settings after the parameter cell. Unknown names stop the run (typo protection)."""
    import nbformat

    index = parameter_cell_index(nb)
    defaults = parameter_defaults(nb.cells[index].source)
    unknown = sorted(set(settings) - set(defaults))
    if unknown:
        raise KeyError(f"{study}: unknown parameter(s) {unknown}; the parameters of this notebook are: {', '.join(sorted(defaults))}")
    if settings:
        lines = ["# Parameters of this run, injected by RUN-STUDIES.py"] + [f"{k} = {v!r}" for k, v in settings.items()]
        cell = nbformat.v4.new_code_cell("\n".join(lines))
        cell.metadata["tags"] = ["injected-parameters"]
        nb.cells.insert(index + 1, cell)
    effective = dict(defaults)
    effective.update(settings)
    return effective


def notebook_parameters(study: str) -> Dict[str, object]:
    import nbformat

    nb = nbformat.read(os.path.join(PROJECT_DIR, STUDIES[study]), as_version=4)
    return parameter_defaults(nb.cells[parameter_cell_index(nb)].source)


def first_line(source: str) -> str:
    for line in source.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line[:70]
    return source.strip().splitlines()[0][:70] if source.strip() else ""


def run_notebook(study: str, settings: Dict[str, object], args) -> Dict[str, object]:
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    name = STUDIES[study]
    path = os.path.join(PROJECT_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    nb = nbformat.read(path, as_version=4)
    effective = inject_parameters(nb, settings, study)

    data_path = effective.get("DATA_PATH")
    if isinstance(data_path, str) and not os.path.exists(os.path.join(PROJECT_DIR, data_path)):
        raise FileNotFoundError(
            f"{study}: input data not found at {data_path!r} (relative to {PROJECT_DIR}).\n"
            f"Put the confidential table there (the data/ folder is never committed) or pass --data PATH.")

    out_dir = os.path.join(PROJECT_DIR, RUNS_DIR)
    os.makedirs(out_dir, exist_ok=True)
    out_path = path if args.inplace else os.path.join(out_dir, name.replace(".ipynb", "_executed.ipynb"))

    client = NotebookClient(nb, timeout=args.timeout, kernel_name=args.kernel, allow_errors=False,
                            resources={"metadata": {"path": PROJECT_DIR}})
    code_cells = [i for i, c in enumerate(nb.cells) if c.cell_type == "code"]
    print(f"\n=== {name}: {len(code_cells)} code cells"
          + (f", parameters {', '.join(f'{k}={v!r}' for k, v in settings.items())}" if settings else "") + " ===", flush=True)
    t_start = time.time()
    status, failed_cell, error, n = "ok", None, None, 0
    try:
        with client.setup_kernel():
            for n, index in enumerate(code_cells, 1):
                cell = nb.cells[index]
                t0 = time.time()
                print(f"  [{n:2d}/{len(code_cells)}] {first_line(cell.source):70s} ", end="", flush=True)
                client.execute_cell(cell, index)
                print(fmt_seconds(time.time() - t0), flush=True)
    except CellExecutionError as exc:
        status, failed_cell = "failed", n
        text = re.sub(r"\x1b\[[0-9;]*m", "", str(exc)).strip()  # drop terminal colour codes
        error = text.splitlines()[-1] if text else repr(exc)
        print("FAILED", flush=True)
    except KeyboardInterrupt:
        status, failed_cell, error = "interrupted", n, "interrupted by the user"
        print("INTERRUPTED", flush=True)
    finally:
        nbformat.write(nb, out_path)
    elapsed = time.time() - t_start
    print(f"=== {name}: {status} in {fmt_seconds(elapsed)}; executed notebook: {os.path.relpath(out_path, PROJECT_DIR)} ===", flush=True)
    if error:
        print(f"    error in code cell {failed_cell}: {error}", flush=True)
    return dict(study=study, status=status, seconds=elapsed, failed_cell=failed_cell, error=error)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run SPATIAL-STUDY.ipynb and TEMPORAL-STUDY.ipynb from start to end.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("\n\n")[1])
    parser.add_argument("--only", choices=sorted(STUDIES), action="append", help="run only this study (repeatable)")
    parser.add_argument("--smoke", action="store_true", help="quick check: SMOKE_TEST = True in both notebooks")
    parser.add_argument("--data", help="path of the input table, relative to the project folder (default: the notebooks' DATA_PATH)")
    parser.add_argument("--set", dest="settings", action="append", default=[], metavar="KEY=VALUE",
                        help="override a parameter for this run (repeatable); applied to every selected notebook that has it")
    parser.add_argument("--inplace", action="store_true",
                        help="write the outputs into the notebooks themselves (they then contain data-derived printouts: clear them before committing)")
    parser.add_argument("--keep-going", action="store_true", help="run the next study even if one fails")
    parser.add_argument("--timeout", type=int, default=None, help="time limit per cell in seconds (default: none)")
    parser.add_argument("--kernel", default="python3", help="Jupyter kernel name (default: python3)")
    args = parser.parse_args(argv)

    check_packages()
    studies = args.only or list(STUDIES)
    settings = parse_settings(args.settings)
    if args.smoke:
        settings["SMOKE_TEST"] = True
    if args.data:
        settings["DATA_PATH"] = args.data

    os.chdir(PROJECT_DIR)
    print(f"project folder: {PROJECT_DIR}\nstudies: {', '.join(studies)}" + ("  (smoke test)" if args.smoke else ""))
    reports = []
    for study in studies:
        nb_params = notebook_parameters(study)
        own = {k: v for k, v in settings.items() if k in nb_params or k in ("SMOKE_TEST", "DATA_PATH")}
        skipped = sorted(set(settings) - set(own))
        if skipped and len(studies) > 1:
            print(f"(not a parameter of {STUDIES[study]}, ignored there: {', '.join(skipped)})")
        elif skipped:
            print(f"unknown parameter(s) for {STUDIES[study]}: {', '.join(skipped)}; its parameters are: {', '.join(sorted(nb_params))}")
            return 2
        try:
            report = run_notebook(study, own, args)
        except (FileNotFoundError, KeyError, RuntimeError) as exc:
            print(f"\n{study}: not run: {exc}")
            report = dict(study=study, status="not run", seconds=0.0, failed_cell=None, error=str(exc))
        reports.append(report)
        if report["status"] == "interrupted" or (report["status"] != "ok" and not args.keep_going):
            break

    print("\nsummary")
    for r in reports:
        print(f"  {STUDIES[r['study']]:22s} {r['status']:12s} {fmt_seconds(r['seconds'])}")
    if all(r["status"] == "ok" for r in reports) and len(reports) == len(studies):
        print("\nnon-confidential outputs: results/spatial/, results/temporal/, figures/spatial/, figures/temporal/")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
