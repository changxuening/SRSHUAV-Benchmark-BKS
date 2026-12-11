"""Run the two-step lexicographic CPLEX MILP formulation on a UAV instance."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "code" / "pamm" / "core"))


def cplex_step(model, limit: float, config: dict) -> dict:
    from cplex.exceptions import CplexError

    solver = model.model
    solver.parameters.timelimit.set(limit)
    solver.parameters.mip.tolerances.mipgap.set(config["mipgap"])
    started = time.perf_counter()
    solver.solve()
    elapsed = time.perf_counter() - started
    solution = solver.solution
    feasible = solution.is_primal_feasible()
    step = (
        model._collect_solution_snapshot()
        if feasible
        else {"status_string": solution.get_status_string(), "status_code": solution.get_status()}
    )
    try:
        bound = solution.MIP.get_best_objective()
    except CplexError:
        bound = None
    if bound is not None and not math.isfinite(bound):
        bound = None
    step.update(
        elapsed_seconds=elapsed,
        time_limit_seconds=limit,
        feasible=feasible,
        best_bound=bound,
        proven_optimal=feasible and model._is_stage_optimal(step, config["proof_gap_tolerance"]),
    )
    return step


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=Path, required=True, help="Path to FUAV instance .txt file")
    parser.add_argument("--horizon", type=float, required=True, help="Planning horizon H in seconds")
    parser.add_argument("--budget-seconds", type=float, default=600.0, help="Total shared wall-clock budget (s)")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()

    inst_path = args.instance.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib-cache"))

    config = json.loads((REPO_ROOT / "code" / "configs" / "cplex.json").read_text(encoding="utf-8"))
    from src.solver.version3 import FUAV_OPCT_MILP_Model
    from utils.load_data import load_ctsp, nums_detec

    lines = inst_path.read_text(encoding="utf-8-sig").splitlines(keepends=True)
    data = load_ctsp(lines, *nums_detec(lines, new_format=True), new_format=True)

    started = time.perf_counter()
    model = FUAV_OPCT_MILP_Model(data, H=args.horizon)
    solver = model.model
    second, step2_skip = None, None
    try:
        with (output / "cplex.log").open("w", encoding="utf-8") as log:
            for set_stream in (
                solver.set_log_stream,
                solver.set_error_stream,
                solver.set_warning_stream,
                solver.set_results_stream,
            ):
                set_stream(log)
            model.build_model()
            model._remove_primary_objective_fix_constraint()
            model._set_primary_objective()
            first = cplex_step(model, args.budget_seconds, config)
            remaining = args.budget_seconds - (time.perf_counter() - started)
            if not first["proven_optimal"]:
                step2_skip = "primary_optimum_unproven"
            elif remaining <= config["minimum_remaining_seconds"]:
                step2_skip = "budget_exhausted"
            else:
                model._add_primary_objective_fix_constraint(first["primary_objective"], tol=config["primary_allowance"])
                model._set_secondary_objective_early_departure()
                second = cplex_step(model, max(remaining, config["stage2_time_floor_seconds"]), config)
        version = solver.get_version()
    finally:
        solver.end()

    summary = {
        "instance": inst_path.name,
        "horizon": args.horizon,
        "budget_seconds": args.budget_seconds,
        "status": "completed" if first["feasible"] else "no_feasible_solution",
        "primary_F1": first.get("primary_objective"),
        "secondary_F2": second.get("secondary_objective") if second else None,
        "primary_proven_optimal": first["proven_optimal"],
        "secondary_proven_optimal": bool(second and second["proven_optimal"]),
        "primary_best_bound": first["best_bound"],
        "primary_gap_ratio": first.get("gap"),
        "step2_skip_reason": step2_skip,
        "solver_version": version,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output / "result.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
