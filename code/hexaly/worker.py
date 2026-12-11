"""One cold-start case with CPLEX's primary/secondary schedule, using Hexaly."""

import argparse
import math
import os
import sys
import time
import traceback
from pathlib import Path

import hexaly.optimizer as hx

import benchmark_model as arc
from common import digest, load, lock, now, save


def native_stat(getter):
    try:
        value = float(getter(0))
    except hx.HxError:
        return None
    return value if math.isfinite(value) and abs(value) < sys.float_info.max else None


def solution_values(data, v):
    selection = {t: int(x.value) for t, x in v["z"].items()}
    assigned = [(j, k) for (j, k), x in v["x"].items() if x.value > 0.5]
    assignments = dict(assigned)
    problems = []
    if len(assignments) != len(assigned):
        problems.append("multiple UAV assignments to the same subtask")
    active_arcs = {u["id"]: [] for u in data["uavs"]}
    for (a, b, k), x in v["y"].items():
        if x.value > 0.5:
            active_arcs[k].append((a,b))
    routes = {}
    for k, edges in active_arcs.items():
        following = dict(edges)
        node, sink = data["depot_departure"], data["depot_return"]
        route, traversed = [], []
        while node in following and len(traversed) <= len(edges):
            successor = following[node]
            traversed.append((node, successor))
            node = successor
            if node == sink:
                break
            route.append(node)
        if edges and (node != sink or len(traversed) != len(edges) or set(traversed) != set(edges)):
            problems.append(f"UAV {k} selected arcs do not form exactly one depot route")
        routes[k] = route
    values = {"selection": selection, "assignment": assignments, "routes": routes,
              "completion": {j: float(x.value) for j,x in v["C"].items()},
              "departure": {k: float(x.value) for k,x in v["s"].items()},
              "return": {k: float(x.value) for k,x in v["e"].items()}}
    return values, problems


def solve_stage(opt, v, data, config, folder, stage, limit, case_start, primary_floor=None):
    opt.param.time_limit = limit
    details = {"case_id": data["instance_id"], "stage": stage, "started_at": now(),
               "native_time_limit_s": opt.param.time_limit, "threads_requested": opt.param.nb_threads,
               "seed": opt.param.seed, "native_gap_limit": opt.param.get_gap_limit(),
               "primary_floor": primary_floor,
               "case_elapsed_at_assignment_s": time.perf_counter()-case_start}
    save(folder / "active.json", {**details, "phase": f"solving_stage{stage}", "pid": os.getpid()}, replace=True)
    print(f"{now()} START stage {stage}, limit {limit}s", flush=True)
    started = time.perf_counter()
    opt.solve()
    wall = time.perf_counter()-started
    native = opt.solution
    status = native.status
    bound = native_stat(native.get_objective_bound)
    gap = native_stat(native.get_objective_gap)
    result = {**details, "finished_at": now(), "solve_wall_s": wall, "native_status": status.name,
              "bound": bound, "native_gap": gap, "absolute_gap": None, "proven": False,
              "native_feasible": status in (hx.HxSolutionStatus.OPTIMAL, hx.HxSolutionStatus.FEASIBLE),
              "validated_feasible": False, "F1": None, "F2": None}
    if result["native_feasible"]:
        values, problems = solution_values(data, v)
        check = arc.verify(data, values, primary_floor)
        primary, secondary = float(v["primary"].value), float(v["secondary"].value)
        tol = config["audit_tolerance"]
        if abs(primary - check["primary_recomputed"]) > tol or abs(secondary - check["secondary_recomputed"]) > tol:
            problems.append("native and recomputed objectives disagree")
        objective = primary if stage == 1 else secondary
        if bound is not None:
            result["absolute_gap"] = abs(bound-objective)
            if (stage == 1 and bound < objective-tol) or (stage == 2 and bound > objective+tol):
                problems.append("bound crosses feasible objective")
        if status == hx.HxSolutionStatus.OPTIMAL and bound is not None and not math.isclose(
                objective, bound, abs_tol=tol, rel_tol=config["proof_gap_tolerance"]):
            problems.append("optimal status with unmatched bound")
        check["violations"].extend(problems)
        check["feasible"] = not check["violations"]
        result.update(values=values, audit=check, native_F1=primary, native_F2=secondary,
                      validated_feasible=check["feasible"])
        if check["feasible"]:
            result.update(F1=check["primary_recomputed"], F2=check["secondary_recomputed"],
                          proven=(status == hx.HxSolutionStatus.OPTIMAL and bound is not None
                                  and gap is not None and 0 <= gap <= config["proof_gap_tolerance"]))
    save(folder / f"stage{stage}.json", result)
    print(f"{now()} FINISHED stage {stage}, {status.name}, feasible={result['validated_feasible']}", flush=True)
    return result


def primary_stop_reason(first):
    if first["native_feasible"] and not first["validated_feasible"]:
        return "primary_failed_independent_validation"
    if first["native_status"] == "INCONSISTENT":
        return "solver_proved_model_inconsistent"
    if not first["native_feasible"]:
        return "no_feasible_primary_solution_returned"
    return "primary_optimality_not_proved"


def run_case(run, ordinal, folder):
    protocol = load(run / "protocol.json")
    case = load(run / "manifest.json")[ordinal]
    arc.TOL = protocol["audit_tolerance"]
    hx.HxVersion.set_license_path(os.environ["HX_LICENSE_PATH"])
    if hx.HxVersion.version != protocol["solver_version"]:
        raise RuntimeError("Hexaly version differs from the frozen protocol")
    begin = now()
    start = time.perf_counter()
    case_input = run / case["input"]
    if digest(case_input) != case["input_sha256"]:
        raise RuntimeError("Frozen input hash mismatch")
    data = dict(load(case_input), instance_id=case["case_id"], horizon=case["H"])
    save(folder / "active.json", {"phase": "building_model", "started_at": begin, "pid": os.getpid()}, replace=True)
    skip, second = None, None
    with hx.HexalyOptimizer() as opt:
        v = arc.build(opt.model, data)
        opt.param.nb_threads = protocol["threads_requested"]
        opt.param.seed = protocol["seed"]
        opt.param.set_gap_limit(protocol["gap_limit"])
        opt.param.verbosity = 1
        opt.param.set_time_between_displays(60)
        build_wall = time.perf_counter()-start
        first = solve_stage(opt, v, data, protocol, folder, 1, case["budget_s"], start)
        if not first["proven"]:
            skip = primary_stop_reason(first)
        elif case["budget_s"]-(time.perf_counter()-start) < 1:
            skip = "shared_budget_below_one_native_second"
        else:
            floor = first["native_F1"] - protocol["retention_epsilon"]
            opt.model.open()
            opt.model.remove_objective(0)
            arc.require_at_least(opt.model, v["primary"], floor)
            opt.model.minimize(v["secondary"])
            opt.model.close()
            remaining = math.floor(case["budget_s"]-(time.perf_counter()-start))
            if remaining >= 1:
                second = solve_stage(opt, v, data, protocol, folder, 2, remaining, start, floor)
            else:
                skip = "shared_budget_below_one_native_second"
    validation_failed = any(s["native_feasible"] and not s["validated_feasible"] for s in (first,second) if s)
    result = {"case_id": case["case_id"], "split": case["split"], "budget_s": case["budget_s"],
              "state": "VALIDATION_FAILED" if validation_failed else "COMPLETED",
              "started_at": begin, "finished_at": now(), "build_and_load_s": build_wall,
              "case_wall_s": time.perf_counter()-start, "stage2_skip_reason": skip,
              "stage1_proven": first["proven"], "both_stages_proven": bool(second and first["proven"] and second["proven"])}
    save(folder / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("ordinal", type=int, help="Zero-based index in the frozen manifest")
    args = parser.parse_args()
    run = args.run.resolve()
    case = load(run / "manifest.json")[args.ordinal]
    folder = run / "cases" / case["case_id"]
    with lock(run / "worker.lock"):
        if (folder / "result.json").exists() or (folder / "worker_started.json").exists():
            raise RuntimeError("This formal case already has a worker attempt")
        save(folder / "worker_started.json", {"case_id": case["case_id"], "pid": os.getpid(), "time": now()})
        try:
            run_case(run, args.ordinal, folder)
        except Exception as exc:
            # Licensing diagnostics can include identifiers; keep only their public error code.
            license_error = isinstance(exc,hx.HxError) and exc.error_code == hx.HxErrorCode.LICENSE
            error = str(exc.error_code) if license_error else f"{type(exc).__name__}: {exc}"
            if not license_error:
                traceback.print_exc()
            save(folder / "result.json", {"case_id": case["case_id"], "state": "TECHNICAL_ERROR",
                 "finished_at": now(), "error": error})
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
