from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.optimize import linprog
except Exception:  # pragma: no cover
    linprog = None

try:
    from .decode import translate_encoding
except Exception:  # pragma: no cover
    from src.algorithm.decode import translate_encoding


@dataclass
class FixedTimingLPResult:
    feasible: bool
    status: str
    message: str
    primary_obj: Optional[float]
    secondary_obj: Optional[float]
    reward: Optional[float]
    duration_cost: Optional[float]
    stage1_duration_cost: Optional[float]
    stage2_duration_cost: Optional[float]
    uav_departure_times: Dict[int, float] = field(default_factory=dict)
    uav_return_times: Dict[int, float] = field(default_factory=dict)
    uav_durations: Dict[int, float] = field(default_factory=dict)
    task_start_times: Dict[int, float] = field(default_factory=dict)
    task_completion_times: Dict[int, float] = field(default_factory=dict)
    route_by_uav: Dict[int, List[int]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    numerical_warnings: List[str] = field(default_factory=list)
    serious_warnings: List[str] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def _as_int_list(values: Iterable[Any]) -> List[int]:
    return [int(v) for v in values]


def _compute_reward_from_T(target_selection: Optional[Sequence[int]], data: Mapping[str, Any]) -> Optional[float]:
    if target_selection is None:
        return None
    rewards = data.get("target_rewards")
    if rewards is None:
        return None
    return float(sum(float(r) for z, r in zip(target_selection, rewards) if int(z) == 1))


def _build_active_tasks_without_helper(
    target_selection: Sequence[int],
    data: Mapping[str, Any],
) -> List[int]:
    chains = data.get("target_task_chains")
    if chains is None:
        raise ValueError("Cannot derive canonical active tasks without helper or data['target_task_chains'].")
    active_tasks: List[int] = []
    task_idx = 0
    for target_pos, chain in enumerate(chains):
        num_subtasks = len(chain)
        if int(target_selection[target_pos]) == 1:
            active_tasks.extend(range(task_idx, task_idx + num_subtasks))
        task_idx += num_subtasks
    return active_tasks


def _extract_fixed_structure_from_chrom(
    chrom: Tuple[Sequence[int], Sequence[int], Sequence[int]],
    helper: Any,
    data: Mapping[str, Any],
    decode_result: Mapping[str, Any],
) -> Tuple[List[int], Dict[int, int], Dict[int, List[int]], List[str]]:
    warnings: List[str] = []
    T, A, _ = chrom
    if helper is not None and hasattr(helper, "build_active_tasks"):
        active_subtasks = _as_int_list(helper.build_active_tasks(T))
    else:
        active_subtasks = _build_active_tasks_without_helper(T, data)
    assigned_uav: Dict[int, int] = {}
    for pos, task_idx in enumerate(active_subtasks):
        assigned_uav[int(task_idx)] = int(A[pos])

    schedule_details = decode_result.get("schedule_details") or {}
    raw_paths = schedule_details.get("uav_paths") or {}
    route_by_uav: Dict[int, List[int]] = {}
    for raw_uav, route in raw_paths.items():
        uav_id = int(raw_uav) + 1
        route_by_uav[uav_id] = _as_int_list(route)

    missing_route_uavs = sorted(
        set(assigned_uav.values()) - {u for u, route in route_by_uav.items() if route}
    )
    if missing_route_uavs:
        warnings.append(f"missing_routes_for_uavs:{','.join(str(v) for v in missing_route_uavs)}")

    return active_subtasks, assigned_uav, route_by_uav, warnings


def solve_fixed_structure_timing_lp(
    chrom: Tuple[Sequence[int], Sequence[int], Sequence[int]],
    data: Mapping[str, Any],
    H: float,
    helper: Any = None,
    flight_time_matrix: Optional[np.ndarray] = None,
    tol: float = 1e-6,
    backend: str = "scipy",
    verbose: bool = False,
    decode_result: Optional[Mapping[str, Any]] = None,
) -> FixedTimingLPResult:
    """
    High-level wrapper:
    1. reuse the current decoder to validate fixed (T, A, P);
    2. extract fixed routes/assignments from the decoder output;
    3. solve the continuous timing LP without changing structure.
    """
    if decode_result is None:
        decode_result = translate_encoding(
            chrom,
            data,
            flight_time_matrix=flight_time_matrix,
            H=H,
        )

    if not bool((decode_result or {}).get("is_feasible", False)):
        violation = (decode_result or {}).get("violation") or {}
        return FixedTimingLPResult(
            feasible=False,
            status="decoder_infeasible",
            message=str(violation.get("detail", "decoder reported infeasible fixed structure")),
            primary_obj=None,
            secondary_obj=None,
            reward=None,
            duration_cost=None,
            stage1_duration_cost=None,
            stage2_duration_cost=None,
            warnings=[],
            diagnostics={"decoder_violation": violation},
        )

    active_subtasks, assigned_uav, route_by_uav, warnings = _extract_fixed_structure_from_chrom(
        chrom,
        helper,
        data,
        decode_result,
    )

    result = solve_timing_lp_from_fixed_routes(
        active_subtasks=active_subtasks,
        assigned_uav=assigned_uav,
        route_by_uav=route_by_uav,
        data=data,
        H=H,
        flight_time_matrix=flight_time_matrix,
        tol=tol,
        backend=backend,
        verbose=verbose,
        target_selection=chrom[0],
    )
    result.warnings = list(result.warnings) + warnings
    result.diagnostics.setdefault("decoder_schedule_details", (decode_result or {}).get("schedule_details"))
    return result


def solve_timing_lp_from_fixed_routes(
    active_subtasks: Sequence[int],
    assigned_uav: Mapping[int, int],
    route_by_uav: Mapping[int, Sequence[int]],
    data: Mapping[str, Any],
    H: float,
    flight_time_matrix: Optional[np.ndarray] = None,
    tol: float = 1e-6,
    backend: str = "scipy",
    verbose: bool = False,
    target_selection: Optional[Sequence[int]] = None,
) -> FixedTimingLPResult:
    """
    Solve a two-stage lexicographic timing LP on a fixed structure.

    Conventions:
    - task ids in `active_subtasks`, `assigned_uav`, and `route_by_uav` are global task indices (0-based);
    - UAV ids in `assigned_uav` and `route_by_uav` are 1-based;
    - result dictionaries use 1-based task ids for readability.
    """
    if backend != "scipy":
        return FixedTimingLPResult(
            feasible=False,
            status="unsupported_backend",
            message=f"Unsupported LP backend: {backend}",
            primary_obj=None,
            secondary_obj=None,
            reward=_compute_reward_from_T(target_selection, data),
            duration_cost=None,
            stage1_duration_cost=None,
            stage2_duration_cost=None,
            warnings=[],
            diagnostics={},
        )

    if linprog is None:
        return FixedTimingLPResult(
            feasible=False,
            status="backend_unavailable",
            message="scipy.optimize.linprog is unavailable",
            primary_obj=None,
            secondary_obj=None,
            reward=_compute_reward_from_T(target_selection, data),
            duration_cost=None,
            stage1_duration_cost=None,
            stage2_duration_cost=None,
            warnings=[],
            diagnostics={},
        )

    if flight_time_matrix is None:
        return FixedTimingLPResult(
            feasible=False,
            status="missing_flight_time_matrix",
            message="flight_time_matrix is required for fixed-structure timing LP",
            primary_obj=None,
            secondary_obj=None,
            reward=_compute_reward_from_T(target_selection, data),
            duration_cost=None,
            stage1_duration_cost=None,
            stage2_duration_cost=None,
            warnings=[],
            diagnostics={},
        )

    active_list = _as_int_list(active_subtasks)
    active_set = set(active_list)
    used_route_by_uav: Dict[int, List[int]] = {
        int(uav_id): _as_int_list(route)
        for uav_id, route in route_by_uav.items()
        if route
    }
    used_uavs = sorted(used_route_by_uav)
    num_uav = len(data["uav_costs"])
    proc_matrix = np.asarray(data["matrix_proce_time"], dtype=float)
    uav_costs = [float(v) for v in data["uav_costs"]]
    max_flight_times = [float(v) for v in data["max_flight_times"]]
    warnings: List[str] = []
    numerical_warnings: List[str] = []
    serious_warnings: List[str] = []
    diagnostics: Dict[str, Any] = {
        "backend": backend,
        "verbose": bool(verbose),
        "active_subtasks": [v + 1 for v in active_list],
        "used_uavs": used_uavs,
        "route_by_uav_0b": {u: list(route) for u, route in used_route_by_uav.items()},
    }
    reward = _compute_reward_from_T(target_selection, data)

    if not active_list or not used_uavs:
        zero_reward = 0.0 if reward is None else float(reward)
        return FixedTimingLPResult(
            feasible=True,
            status="optimal_empty_structure",
            message="No active tasks/UAV routes; LP timing is trivially feasible.",
            primary_obj=zero_reward,
            secondary_obj=0.0,
            reward=zero_reward,
            duration_cost=0.0,
            stage1_duration_cost=0.0,
            stage2_duration_cost=0.0,
            uav_departure_times={},
            uav_return_times={},
            uav_durations={},
            task_start_times={},
            task_completion_times={},
            route_by_uav={},
            warnings=warnings,
            diagnostics=diagnostics,
        )

    for task_idx in active_list:
        if task_idx not in assigned_uav:
            return FixedTimingLPResult(
                feasible=False,
                status="invalid_structure",
                message=f"Missing assigned UAV for active task {task_idx + 1}",
                primary_obj=None,
                secondary_obj=None,
                reward=_compute_reward_from_T(target_selection, data),
                duration_cost=None,
                stage1_duration_cost=None,
                stage2_duration_cost=None,
                warnings=warnings,
                diagnostics=diagnostics,
            )

    for uav_id, route in used_route_by_uav.items():
        if uav_id < 1 or uav_id > num_uav:
            return FixedTimingLPResult(
                feasible=False,
                status="invalid_structure",
                message=f"Invalid UAV id in route_by_uav: {uav_id}",
                primary_obj=None,
                secondary_obj=None,
                reward=_compute_reward_from_T(target_selection, data),
                duration_cost=None,
                stage1_duration_cost=None,
                stage2_duration_cost=None,
                warnings=warnings,
                diagnostics=diagnostics,
            )
        for task_idx in route:
            if task_idx not in active_set:
                warnings.append(f"route_contains_inactive_task:{uav_id}:{task_idx + 1}")
            assigned = int(assigned_uav.get(task_idx, -1))
            if assigned != uav_id:
                warnings.append(f"route_assignment_mismatch:{task_idx + 1}:{assigned}->{uav_id}")

    # Constant endurance check under fixed structure.
    fixed_load_by_uav: Dict[int, float] = {}
    proc_time_by_task: Dict[int, float] = {}
    for task_idx in active_list:
        uav_id = int(assigned_uav[task_idx])
        proc_time_by_task[task_idx] = float(proc_matrix[task_idx, uav_id - 1])

    for uav_id, route in used_route_by_uav.items():
        uav_idx = uav_id - 1
        total_load = 0.0
        prev_node = 0
        for task_idx in route:
            node = task_idx + 1
            total_load += float(flight_time_matrix[uav_idx, prev_node, node])
            total_load += float(proc_time_by_task[task_idx])
            prev_node = node
        total_load += float(flight_time_matrix[uav_idx, prev_node, 0])
        fixed_load_by_uav[uav_id] = total_load
        if total_load > max_flight_times[uav_idx] + tol:
            return FixedTimingLPResult(
                feasible=False,
                status="endurance_infeasible",
                message=(
                    f"Fixed route load exceeds endurance for UAV {uav_id}: "
                    f"{total_load:.6f} > {max_flight_times[uav_idx]:.6f}"
                ),
                primary_obj=None,
                secondary_obj=None,
                reward=_compute_reward_from_T(target_selection, data),
                duration_cost=None,
                stage1_duration_cost=None,
                stage2_duration_cost=None,
                warnings=warnings,
                diagnostics={**diagnostics, "fixed_load_by_uav": fixed_load_by_uav},
            )

    task_var_index = {task_idx: pos for pos, task_idx in enumerate(active_list)}
    s_var_index = {uav_id: len(task_var_index) + pos for pos, uav_id in enumerate(used_uavs)}
    e_var_index = {
        uav_id: len(task_var_index) + len(used_uavs) + pos
        for pos, uav_id in enumerate(used_uavs)
    }
    num_vars = len(task_var_index) + 2 * len(used_uavs)

    bounds: List[Tuple[float, float]] = [(0.0, float(H)) for _ in range(num_vars)]
    A_ub: List[List[float]] = []
    b_ub: List[float] = []

    def add_ub(lhs: Dict[int, float], rhs: float) -> None:
        row = [0.0] * num_vars
        for idx, coef in lhs.items():
            row[int(idx)] = float(coef)
        A_ub.append(row)
        b_ub.append(float(rhs))

    for uav_id in used_uavs:
        # e_k >= s_k  <=>  s_k - e_k <= 0
        add_ub({s_var_index[uav_id]: 1.0, e_var_index[uav_id]: -1.0}, 0.0)

        route = used_route_by_uav[uav_id]
        first_task = route[0]
        first_travel = float(flight_time_matrix[uav_id - 1, 0, first_task + 1])
        add_ub(
            {s_var_index[uav_id]: 1.0, task_var_index[first_task]: -1.0},
            -first_travel,
        )

        for prev_task, curr_task in zip(route[:-1], route[1:]):
            lag = float(proc_time_by_task[prev_task]) + float(
                flight_time_matrix[uav_id - 1, prev_task + 1, curr_task + 1]
            )
            add_ub(
                {task_var_index[prev_task]: 1.0, task_var_index[curr_task]: -1.0},
                -lag,
            )

        last_task = route[-1]
        back_travel = float(flight_time_matrix[uav_id - 1, last_task + 1, 0])
        add_ub(
            {task_var_index[last_task]: 1.0, e_var_index[uav_id]: -1.0},
            -(float(proc_time_by_task[last_task]) + back_travel),
        )

    for pred_task_1b, succ_task_1b in data.get("P_set", []):
        pred_task = int(pred_task_1b) - 1
        succ_task = int(succ_task_1b) - 1
        if pred_task not in active_set or succ_task not in active_set:
            continue
        add_ub(
            {task_var_index[pred_task]: 1.0, task_var_index[succ_task]: -1.0},
            -float(proc_time_by_task[pred_task]),
        )
        delta = (data.get("relative_time_windows") or {}).get((pred_task_1b, succ_task_1b))
        if delta is not None:
            add_ub(
                {task_var_index[succ_task]: 1.0, task_var_index[pred_task]: -1.0},
                float(proc_time_by_task[pred_task]) + float(delta),
            )

    A_ub_arr = np.asarray(A_ub, dtype=float) if A_ub else None
    b_ub_arr = np.asarray(b_ub, dtype=float) if b_ub else None

    c_stage1 = np.zeros(num_vars, dtype=float)
    for uav_id in used_uavs:
        cost = float(uav_costs[uav_id - 1])
        c_stage1[s_var_index[uav_id]] = -cost
        c_stage1[e_var_index[uav_id]] = cost

    stage1 = linprog(
        c=c_stage1,
        A_ub=A_ub_arr,
        b_ub=b_ub_arr,
        bounds=bounds,
        method="highs",
        options={"threads": 1},
    )
    diagnostics["stage1_solver_status"] = {
        "success": bool(stage1.success),
        "status": int(stage1.status),
        "message": str(stage1.message),
    }
    diagnostics["fixed_load_by_uav"] = fixed_load_by_uav
    if not stage1.success:
        return FixedTimingLPResult(
            feasible=False,
            status="stage1_infeasible",
            message=str(stage1.message),
            primary_obj=None,
            secondary_obj=None,
            reward=_compute_reward_from_T(target_selection, data),
            duration_cost=None,
            stage1_duration_cost=None,
            stage2_duration_cost=None,
            warnings=warnings,
            diagnostics=diagnostics,
        )
    if int(stage1.status) != 0:
        serious_warnings.append("lp_status_not_optimal:stage1")

    stage1_duration_cost = float(stage1.fun)
    lp_tol = max(float(tol), 1e-8)
    lp_warning_tol = max(1e-5, 10.0 * float(tol))
    c_stage2 = np.zeros(num_vars, dtype=float)
    for uav_id in used_uavs:
        c_stage2[s_var_index[uav_id]] = 1.0

    stage2_A_ub = np.asarray(A_ub, dtype=float) if A_ub else np.empty((0, num_vars), dtype=float)
    stage2_b_ub = np.asarray(b_ub, dtype=float) if b_ub else np.empty((0,), dtype=float)
    stage2_A_ub = np.vstack([stage2_A_ub, c_stage1.reshape(1, -1)])
    stage2_b_ub = np.append(stage2_b_ub, stage1_duration_cost + lp_tol)

    stage2 = linprog(
        c=c_stage2,
        A_ub=stage2_A_ub,
        b_ub=stage2_b_ub,
        bounds=bounds,
        method="highs",
        options={"threads": 1},
    )
    diagnostics["stage2_solver_status"] = {
        "success": bool(stage2.success),
        "status": int(stage2.status),
        "message": str(stage2.message),
    }
    if not stage2.success:
        return FixedTimingLPResult(
            feasible=False,
            status="stage2_infeasible",
            message=str(stage2.message),
            primary_obj=None,
            secondary_obj=None,
            reward=_compute_reward_from_T(target_selection, data),
            duration_cost=None,
            stage1_duration_cost=stage1_duration_cost,
            stage2_duration_cost=None,
            warnings=warnings,
            diagnostics=diagnostics,
        )
    if int(stage2.status) != 0:
        serious_warnings.append("lp_status_not_optimal:stage2")

    x = np.asarray(stage2.x, dtype=float)
    raw_stage2_duration_cost = float(np.dot(c_stage1, x))
    secondary_obj = float(np.dot(c_stage2, x))
    duration_drift = raw_stage2_duration_cost - stage1_duration_cost
    if raw_stage2_duration_cost <= stage1_duration_cost + lp_tol:
        stage2_duration_cost = stage1_duration_cost
        if duration_drift > 1e-12:
            numerical_warnings.append("stage2_objective_drift_within_tolerance")
    elif raw_stage2_duration_cost <= stage1_duration_cost + lp_warning_tol:
        stage2_duration_cost = stage1_duration_cost
        numerical_warnings.append("stage2_duration_cost_exceeds_stage1_optimum_within_tolerance")
        numerical_warnings.append("stage2_objective_drift_within_tolerance")
    else:
        stage2_duration_cost = raw_stage2_duration_cost
        serious_warnings.append("stage2_duration_cost_exceeds_stage1_optimum_beyond_tolerance")
        serious_warnings.append("primary_objective_drift_beyond_tolerance")

    task_start_times = {
        task_idx + 1: float(x[task_var_index[task_idx]])
        for task_idx in active_list
    }
    task_completion_times = {
        task_idx + 1: float(x[task_var_index[task_idx]] + proc_time_by_task[task_idx])
        for task_idx in active_list
    }
    uav_departure_times = {
        uav_id: float(x[s_var_index[uav_id]])
        for uav_id in used_uavs
    }
    uav_return_times = {
        uav_id: float(x[e_var_index[uav_id]])
        for uav_id in used_uavs
    }
    uav_durations = {
        uav_id: max(0.0, uav_return_times[uav_id] - uav_departure_times[uav_id])
        for uav_id in used_uavs
    }

    reward = _compute_reward_from_T(target_selection, data)
    primary_obj = None if reward is None else float(reward - stage2_duration_cost)

    diagnostics["objective_check"] = {
        "stage1_duration_cost": stage1_duration_cost,
        "stage2_duration_cost_raw": raw_stage2_duration_cost,
        "stage2_duration_cost_effective": stage2_duration_cost,
        "duration_drift_raw": duration_drift,
        "sum_departures": secondary_obj,
        "cost_lock_tolerance": lp_tol,
        "warning_tolerance": lp_warning_tol,
    }
    warnings = list(warnings) + list(numerical_warnings) + list(serious_warnings)

    return FixedTimingLPResult(
        feasible=True,
        status="optimal",
        message="fixed-structure timing LP solved successfully",
        primary_obj=primary_obj,
        secondary_obj=secondary_obj,
        reward=reward,
        duration_cost=stage2_duration_cost,
        stage1_duration_cost=stage1_duration_cost,
        stage2_duration_cost=stage2_duration_cost,
        uav_departure_times=uav_departure_times,
        uav_return_times=uav_return_times,
        uav_durations=uav_durations,
        task_start_times=task_start_times,
        task_completion_times=task_completion_times,
        route_by_uav={u: [task_idx + 1 for task_idx in route] for u, route in used_route_by_uav.items()},
        warnings=warnings,
        numerical_warnings=numerical_warnings,
        serious_warnings=serious_warnings,
        diagnostics=diagnostics,
    )
