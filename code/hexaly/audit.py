import ast
import os
from pathlib import Path
import hashlib
import cplex
from cplex.exceptions import CplexError
import numpy as np
from benchmark_data import SOURCE as RUN
from check_loader_equivalence import functions_from

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def check_hash(path, expected):
    assert digest(path) == expected, f"Source hash changed: {path}"

def original_code(protocol):
    paths = {name: Path(__file__).resolve().parent / name for name in protocol["original_sources"]}
    model = paths["version3.py"]
    for path in (model, paths["load_data.py"], paths["travel_time.py"]):
        check_hash(path, protocol["original_sources"][path.name])
    scope = {"np": np, "cplex": cplex, "CplexError": CplexError, "os": os, "script_dir": str(model.parent)}
    functions_from(paths["load_data.py"], {"nums_detec_new", "_parse_target_line_new", "load_ctsp_new"}, scope)
    functions_from(paths["travel_time.py"], {"get_subtask_flight_time_matrix"}, scope)
    tree = ast.parse(model.read_text(encoding="utf-8-sig"))
    cls, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FUAV_OPCT_MILP_Model"]
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(model), "exec"), scope)
    return scope, model.parents[2]

def original_input(case, data, scope):
    raw = RUN / "raw" / (Path(case["input"]).stem + ".txt")
    check_hash(raw, case["raw_sha256"])
    lines = raw.read_text(encoding="utf-8-sig").splitlines(keepends=True)
    src = scope["load_ctsp_new"](lines, *scope["nums_detec_new"](lines))
    f = scope["get_subtask_flight_time_matrix"](src)
    np.testing.assert_array_equal(f, data["travel_times"])
    for field, items, key in [("target_rewards", "targets", "reward"), ("uav_costs", "uavs", "cost"),
                              ("uav_speeds", "uavs", "speed"), ("max_flight_times", "uavs", "endurance")]:
        np.testing.assert_array_equal(src[field], [r[key] for r in data[items]])
    for j in data["subtasks"]:
        idx = j["id"]-1
        assert src["task_to_target"][idx] == j["target"]-1
        assert j["id"] in data["targets"][j["target"]-1]["subtasks"]
        assert j["processing_times"]
        for k in data["uavs"]:
            i = k["id"]-1
            p = j["processing_times"].get(str(i+1))
            assert bool(src["matrix_task_uav_feasible"][idx, i]) == (p is not None)
            assert src["matrix_proce_time"][idx, i] == (np.inf if p is None else p)
    edges = {(e["predecessor"], e["successor"]): e["max_lag"] for e in data["precedence"]}
    assert src["P_set"] == set(edges)
    assert all(src["relative_time_windows"].get(pair) == lag for pair, lag in edges.items())
    minimum = min(float(f[f > 0].min()), min(p for j in data["subtasks"] for p in j["processing_times"].values()))
    assert minimum > 1e-6
    return src, minimum

def original_problem(scope, src, case, floor):
    original = scope["FUAV_OPCT_MILP_Model"](src, H=case["H"])
    problem = original.build_model()
    if floor is not None:
        original._add_primary_objective_fix_constraint(floor, tol=0.)
        original._set_secondary_objective_early_departure()
    problem.parameters.threads.set(1)
    problem.parameters.simplex.tolerances.feasibility.set(1e-9)
    problem.parameters.simplex.tolerances.optimality.set(1e-9)
    return problem
