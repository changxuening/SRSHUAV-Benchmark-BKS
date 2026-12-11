# File: src/algorithm/fitness.py

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha1
from typing import Any, Dict, List, Optional, Tuple

try:
    from .decode import translate_encoding
    from .fixed_structure_timing_lp import FixedTimingLPResult, solve_fixed_structure_timing_lp
except Exception:  # pragma: no cover
    from src.algorithm.decode import translate_encoding
    from src.algorithm.fixed_structure_timing_lp import (
        FixedTimingLPResult,
        solve_fixed_structure_timing_lp,
    )

try:  # Optional helper for flight-time matrix reconstruction when missing.
    from utils.travel_time import get_subtask_flight_time_matrix
except Exception:  # pragma: no cover
    get_subtask_flight_time_matrix = None


def compute_objective(encoding, data, schedule_details):
    """
    Compute the objective for a feasible solution:
        F(x) = sum(selected target rewards) - sum_k h_k * (e_k - s_k)
    """
    target_selection, _, _ = encoding
    rewards = data['target_rewards']
    uav_costs = data['uav_costs']

    total_reward = 0.0
    for z_i, r_i in zip(target_selection, rewards):
        if z_i == 1:
            total_reward += float(r_i)

    uav_departure_times = schedule_details.get('uav_departure_times', {})
    uav_return_info = schedule_details.get('uav_return_info', {})

    total_uav_cost = 0.0
    num_uav = len(uav_costs)
    for k in range(num_uav):
        key = k + 1
        if key not in uav_departure_times or key not in uav_return_info:
            continue
        s_k = float(uav_departure_times[key])
        e_k = float(uav_return_info[key]['return_time'])
        active_time = max(0.0, e_k - s_k)
        total_uav_cost += float(uav_costs[k]) * active_time

    return total_reward - total_uav_cost


def compute_secondary_objective(schedule_details):
    """
    Compute the secondary objective:
        F2 = sum_k s_k
    where s_k is the UAV departure time (0 for unused UAVs).
    """
    uav_departure_times = schedule_details.get('uav_departure_times', {})
    return float(sum(float(v) for v in uav_departure_times.values()))


INFEASIBILITY_CLASS_SEVERITY = {
    "timing_repairable_infeasible": 1.0,
    "assignment_or_route_infeasible": 2.0,
    "resource_lower_bound_overload": 3.0,
    "ub_dominated": 4.0,
    "hard_capability_infeasible": 5.0,
    "unknown_infeasible": 6.0,
}


def classify_infeasibility_class(violation_type: str) -> str:
    v = str(violation_type or "").upper()
    if v in {"CAPABILITY"}:
        return "hard_capability_infeasible"
    if v in {"UB_DOMINATED"}:
        return "ub_dominated"
    if v in {"ENDURANCE", "PLANNING_HORIZON"}:
        return "resource_lower_bound_overload"
    if v in {"TIME_WINDOW", "TIMING_LP_INFEASIBLE_AFTER_DECODER_FEASIBLE"}:
        return "timing_repairable_infeasible"
    if v in {"ENCODING", "DEADLOCK", "ASSIGNMENT_OR_ROUTE_INFEASIBLE"}:
        return "assignment_or_route_infeasible"
    return "unknown_infeasible"


def _extract_first_violation_value(
    violation_type: str,
    violation_detail: Dict[str, Any],
    H: float,
    fallback: float,
) -> float:
    v = str(violation_type or "").upper()
    detail = violation_detail if isinstance(violation_detail, dict) else {}
    if v == "TIME_WINDOW":
        actual = float(detail.get("actual_delay", 0.0))
        bound = max(1e-6, float(detail.get("max_delay", 0.0)))
        return max(0.0, actual - bound)
    if v == "ENDURANCE":
        actual = float(detail.get("total_energy_drain", 0.0))
        bound = max(1e-6, float(detail.get("max_endurance", 0.0)))
        return max(0.0, actual - bound)
    if v == "PLANNING_HORIZON":
        actual = float(detail.get("return_time", 0.0))
        bound = max(1e-6, float(detail.get("H", H)))
        return max(0.0, actual - bound)
    if v in {"DEADLOCK", "ENCODING", "CAPABILITY", "ASSIGNMENT_OR_ROUTE_INFEASIBLE"}:
        return 1.0
    return max(0.0, float(fallback))


def _compute_first_timing_violation_normalized(
    violation_type: str,
    violation_detail: Dict[str, Any],
    H: float,
) -> float:
    v = str(violation_type or "").upper()
    detail = violation_detail if isinstance(violation_detail, dict) else {}
    if v == "TIME_WINDOW":
        actual = float(detail.get("actual_delay", 0.0))
        bound = max(1e-6, float(detail.get("max_delay", 0.0)))
        return max(0.0, (actual - bound) / bound)
    if v == "PLANNING_HORIZON":
        actual = float(detail.get("return_time", 0.0))
        bound = max(1e-6, float(detail.get("H", H)))
        return max(0.0, (actual - bound) / bound)
    if v in {"DEADLOCK", "TIMING_LP_INFEASIBLE_AFTER_DECODER_FEASIBLE"}:
        return 1.0
    return 0.0


def _build_target_subtask_globals(data: Dict[str, Any], num_targets: int) -> Dict[int, List[int]]:
    target_subtask_globals: Dict[int, List[int]] = {i + 1: [] for i in range(num_targets)}
    task_idx_counter = 0
    for i in range(num_targets):
        num_tasks_on_target = len(data["target_task_chains"][i])
        for j in range(num_tasks_on_target):
            target_subtask_globals[i + 1].append(task_idx_counter + j)
        task_idx_counter += num_tasks_on_target
    return target_subtask_globals


def _safe_flight_time_matrix(
    data: Dict[str, Any],
    flight_time_matrix: Optional[Any],
):
    if flight_time_matrix is not None:
        return flight_time_matrix
    if get_subtask_flight_time_matrix is None:
        return None
    try:
        return get_subtask_flight_time_matrix(data)
    except Exception:
        return None


def _build_route_context_from_encoding(
    encoding,
    data: Dict[str, Any],
) -> Dict[str, Any]:
    T, A, P = encoding
    num_targets = len(data.get("target_rewards", []))
    num_uav = len(data.get("uav_costs", []))
    target_subtask_globals = _build_target_subtask_globals(data, num_targets)

    active_tasks: List[int] = []
    for tid in range(1, num_targets + 1):
        if int(T[tid - 1]) == 1:
            active_tasks.extend(target_subtask_globals[tid])
    num_required_tasks = len(active_tasks)
    denom = max(1, num_required_tasks)

    assignment_err_count = 0.0
    capability_err_count = 0.0

    if len(A) != num_required_tasks:
        assignment_err_count += abs(len(A) - num_required_tasks)
    if len(P) != num_required_tasks:
        assignment_err_count += abs(len(P) - num_required_tasks)

    global_task_to_apos = {g_idx: pos for pos, g_idx in enumerate(active_tasks)}
    target_occurrence_counter = {i + 1: 0 for i in range(num_targets)}
    decoded_task_seq: List[int] = []
    decoded_uav_seq: List[int] = []
    feasible_matrix = data["matrix_task_uav_feasible"]

    for target_id_raw in P:
        try:
            target_id = int(target_id_raw)
        except Exception:
            assignment_err_count += 1.0
            continue
        if target_id < 1 or target_id > num_targets:
            assignment_err_count += 1.0
            continue
        if int(T[target_id - 1]) != 1:
            assignment_err_count += 1.0
            continue

        occ = target_occurrence_counter[target_id]
        task_list = target_subtask_globals[target_id]
        if occ >= len(task_list):
            assignment_err_count += 1.0
            continue
        global_task_idx = task_list[occ]
        target_occurrence_counter[target_id] = occ + 1

        a_pos = global_task_to_apos.get(global_task_idx)
        if a_pos is None or a_pos < 0 or a_pos >= len(A):
            assignment_err_count += 1.0
            continue
        try:
            uav_id = int(A[a_pos])
        except Exception:
            assignment_err_count += 1.0
            continue
        uav_idx = uav_id - 1
        if uav_idx < 0 or uav_idx >= num_uav:
            assignment_err_count += 1.0
            continue

        if int(feasible_matrix[global_task_idx, uav_idx]) == 0:
            capability_err_count += 1.0

        decoded_task_seq.append(global_task_idx)
        decoded_uav_seq.append(uav_idx)

    for tid in range(1, num_targets + 1):
        if int(T[tid - 1]) != 1:
            continue
        expected = len(target_subtask_globals[tid])
        used = target_occurrence_counter[tid]
        if used != expected:
            assignment_err_count += abs(used - expected)

    assignment_violation = float(max(0.0, assignment_err_count / float(denom)))
    capability_violation = float(max(0.0, capability_err_count / float(denom)))
    return {
        "decoded_task_seq": decoded_task_seq,
        "decoded_uav_seq": decoded_uav_seq,
        "num_uav": num_uav,
        "assignment_violation": assignment_violation,
        "capability_violation": capability_violation,
    }


def _compute_route_load_components(
    data: Dict[str, Any],
    H: float,
    decoded_task_seq: List[int],
    decoded_uav_seq: List[int],
    num_uav: int,
    flight_time_matrix: Optional[Any],
) -> Tuple[float, float]:
    if flight_time_matrix is None:
        return 0.0, 0.0

    uav_routes: Dict[int, List[int]] = {u: [] for u in range(num_uav)}
    for idx, uav_idx in enumerate(decoded_uav_seq):
        if uav_idx not in uav_routes:
            uav_routes[uav_idx] = []
        uav_routes[uav_idx].append(decoded_task_seq[idx])

    proc_matrix = data["matrix_proce_time"]
    max_flight_times = data["max_flight_times"]
    denom_h = max(1e-6, float(H))
    route_load_overload = 0.0
    horizon_overload = 0.0

    for uav_idx in range(num_uav):
        route = uav_routes.get(uav_idx, [])
        if not route:
            continue
        travel_sum = 0.0
        proc_sum = 0.0
        first_node = int(route[0]) + 1
        travel_sum += float(flight_time_matrix[uav_idx, 0, first_node])
        prev_node = first_node
        for task_idx in route:
            node = int(task_idx) + 1
            if node != prev_node:
                travel_sum += float(flight_time_matrix[uav_idx, prev_node, node])
            prev_node = node
            proc_sum += float(proc_matrix[task_idx, uav_idx])
        travel_sum += float(flight_time_matrix[uav_idx, prev_node, 0])

        load_k = float(travel_sum + proc_sum)
        e_k = max(1e-6, float(max_flight_times[uav_idx]))
        route_load_overload += max(0.0, (load_k - e_k) / e_k)
        horizon_overload += max(0.0, (load_k - denom_h) / denom_h)

    return float(route_load_overload), float(horizon_overload)


def _build_infeasible_metadata(
    encoding,
    data: Dict[str, Any],
    decode_result: Dict[str, Any],
    violation_type: str,
    violation_value: float,
    H: float,
    flight_time_matrix: Optional[Any],
) -> Dict[str, Any]:
    T = list(encoding[0]) if isinstance(encoding, tuple) and len(encoding) == 3 else []
    rewards_raw = data.get("target_rewards")
    if rewards_raw is None:
        rewards = []
    else:
        rewards = list(rewards_raw)
    selected_task_count = int(sum(1 for v in T if int(v) == 1))
    selected_reward = float(
        sum(float(rewards[i]) for i, v in enumerate(T) if int(v) == 1 and i < len(rewards))
    )
    taskset_upper_bound = float(selected_reward)

    violation = decode_result.get("violation") or {}
    detail = violation.get("detail") if isinstance(violation, dict) else {}
    detail_dict = detail if isinstance(detail, dict) else {}
    first_violation_type = str(violation_type or "UNKNOWN")
    first_violation_value = float(
        _extract_first_violation_value(
            violation_type=first_violation_type,
            violation_detail=detail_dict,
            H=H,
            fallback=violation_value,
        )
    )

    route_context = _build_route_context_from_encoding(encoding=encoding, data=data)
    ftm = _safe_flight_time_matrix(
        data=data,
        flight_time_matrix=flight_time_matrix if flight_time_matrix is not None else decode_result.get("flight_time_matrix"),
    )
    route_load_overload, horizon_overload = _compute_route_load_components(
        data=data,
        H=H,
        decoded_task_seq=route_context["decoded_task_seq"],
        decoded_uav_seq=route_context["decoded_uav_seq"],
        num_uav=route_context["num_uav"],
        flight_time_matrix=ftm,
    )
    resource_lower_bound_overload = 0.0  # Placeholder until a reliable global LB metric is exposed.
    first_timing_violation_normalized = float(
        _compute_first_timing_violation_normalized(
            violation_type=first_violation_type,
            violation_detail=detail_dict,
            H=H,
        )
    )
    violation_vector = {
        "assignment_violation": float(route_context["assignment_violation"]),
        "capability_violation": float(route_context["capability_violation"]),
        "route_load_overload": float(route_load_overload),
        "resource_lower_bound_overload": float(resource_lower_bound_overload),
        "horizon_overload_if_available": float(horizon_overload),
        "first_timing_violation_normalized": float(first_timing_violation_normalized),
    }
    normalized = float(
        violation_vector["assignment_violation"]
        + violation_vector["capability_violation"]
        + violation_vector["route_load_overload"]
        + violation_vector["resource_lower_bound_overload"]
        + violation_vector["first_timing_violation_normalized"]
    )
    infeasibility_class = classify_infeasibility_class(violation_type)
    severity = float(
        INFEASIBILITY_CLASS_SEVERITY.get(
            infeasibility_class,
            INFEASIBILITY_CLASS_SEVERITY["unknown_infeasible"],
        )
    )
    t_key = "".join("1" if int(v) == 1 else "0" for v in T) if T else "NA"
    carrier_key = sha1(f"{infeasibility_class}|{t_key}".encode("utf-8")).hexdigest()[:16]
    return {
        "first_violation_type": first_violation_type,
        "first_violation_value": first_violation_value,
        "violation_vector": violation_vector,
        "infeasibility_class": infeasibility_class,
        "infeasibility_severity": severity,
        "normalized_violation": normalized,
        "taskset_upper_bound": taskset_upper_bound,
        "selected_reward": selected_reward,
        "selected_task_count": selected_task_count,
        "carrier_key": carrier_key,
    }


def build_rank_key(
    feasible: bool,
    primary_obj: Optional[float],
    secondary_obj: Optional[float],
    violation_value: float,
    infeasibility_severity: float = 0.0,
    normalized_violation: float = 0.0,
    taskset_upper_bound: float = 0.0,
    selected_reward: float = 0.0,
) -> Tuple[float, float, float, float, float, float]:
    """
    Build a comparison key where larger is always better under Python tuple comparison.

    Convention:
      - feasible:   (1, primary_obj, -secondary_obj, 0, 0, 0)
      - infeasible: (0, -severity, -normalized_violation, taskset_upper_bound, selected_reward, 0)
    """
    if feasible:
        p = float(primary_obj) if primary_obj is not None else float("-inf")
        s = float(secondary_obj) if secondary_obj is not None else float("inf")
        return (1.0, p, -s, 0.0, 0.0, 0.0)

    sev = max(0.0, float(infeasibility_severity))
    norm_v = max(0.0, float(normalized_violation))
    ub = float(taskset_upper_bound)
    reward = float(selected_reward)
    return (0.0, -sev, -norm_v, ub, reward, 0.0)


@dataclass(frozen=True)
class EvaluatedChromosome:
    chrom: Any
    feasible: bool
    primary_obj: Optional[float]
    secondary_obj: Optional[float]
    rank_key: Tuple[Any, ...]
    decode_result: Dict[str, Any]
    violation_type: Optional[str]
    violation_value: float
    # Transitional backward-compatibility score for legacy operators.
    # Feasible: fitness may equal primary_obj.
    # Infeasible: fitness is a negative penalty-like score.
    # Lexicographic comparison must use rank_key / dominates(), not this field.
    fitness: float
    first_violation_type: Optional[str] = None
    first_violation_value: float = 0.0
    violation_vector: Optional[Dict[str, float]] = None
    infeasibility_class: Optional[str] = None
    infeasibility_severity: float = 0.0
    normalized_violation: float = 0.0
    taskset_upper_bound: Optional[float] = None
    selected_reward: Optional[float] = None
    selected_task_count: int = 0
    carrier_key: Optional[str] = None


def dominates(eval_a: EvaluatedChromosome, eval_b: EvaluatedChromosome) -> bool:
    """Return True iff eval_a is strictly better than eval_b under rank_key."""
    return tuple(eval_a.rank_key) > tuple(eval_b.rank_key)


def better_than(eval_a: EvaluatedChromosome, eval_b: EvaluatedChromosome) -> bool:
    """Alias for dominates()."""
    return dominates(eval_a, eval_b)


def _evaluate_fitness_from_decode_result(
    encoding,
    data,
    decode_result,
    H=3600.0,
    M_str=9999.0,
    alpha_tw=10.0,
    alpha_endurance=100.0,
    alpha_horizon=100.0,
):
    """Compute fitness from an existing decode result."""
    if decode_result.get('is_feasible', False):
        schedule_details = decode_result['schedule_details']
        return compute_objective(encoding, data, schedule_details), 1

    violation = decode_result.get('violation', None)
    if violation is None:
        return -float(M_str), 0

    vtype = violation.get('type', 'ENCODING')
    if vtype in ('ENCODING', 'CAPABILITY', 'DEADLOCK'):
        return -float(M_str), 0

    scheduled_count = violation.get('scheduled_count', 0)
    num_required = violation.get('num_required_tasks', 0)
    if num_required > 0:
        rho = scheduled_count / float(num_required)
    else:
        rho = 0.0
    rho = max(0.0, min(1.0, rho))

    detail = violation.get('detail', {})

    if vtype == 'TIME_WINDOW':
        actual_delay = float(detail.get('actual_delay', 0.0))
        max_delay = float(detail.get('max_delay', 0.0))
        delta = max(0.0, actual_delay - max_delay)
        penalty = alpha_tw * delta * (1.0 - rho)
        return -penalty, 0

    if vtype == 'ENDURANCE':
        total_energy = float(detail.get('total_energy_drain', 0.0))
        max_endurance = float(detail.get('max_endurance', 0.0))
        delta = max(0.0, total_energy - max_endurance)
        penalty = alpha_endurance * delta * (1.0 - rho)
        return -penalty, 0

    if vtype == 'PLANNING_HORIZON':
        return_time = float(detail.get('return_time', 0.0))
        horizon = float(detail.get('H', H))
        delta = max(0.0, return_time - horizon)
        penalty = alpha_horizon * delta * (1.0 - rho)
        return -penalty, 0

    return -float(M_str), 0


def _timing_lp_result_to_dict(lp_result: FixedTimingLPResult) -> Dict[str, Any]:
    return {
        "feasible": bool(lp_result.feasible),
        "status": str(lp_result.status),
        "message": str(lp_result.message),
        "primary_obj": lp_result.primary_obj,
        "secondary_obj": lp_result.secondary_obj,
        "reward": lp_result.reward,
        "duration_cost": lp_result.duration_cost,
        "stage1_duration_cost": lp_result.stage1_duration_cost,
        "stage2_duration_cost": lp_result.stage2_duration_cost,
        "uav_departure_times": dict(lp_result.uav_departure_times),
        "uav_return_times": dict(lp_result.uav_return_times),
        "uav_durations": dict(lp_result.uav_durations),
        "task_start_times": dict(lp_result.task_start_times),
        "task_completion_times": dict(lp_result.task_completion_times),
        "route_by_uav": dict(lp_result.route_by_uav),
        "warnings": list(lp_result.warnings),
        "numerical_warnings": list(lp_result.numerical_warnings),
        "serious_warnings": list(lp_result.serious_warnings),
        "numerical_warning_count": len(lp_result.numerical_warnings),
        "serious_warning_count": len(lp_result.serious_warnings),
        "diagnostics": dict(lp_result.diagnostics),
    }


def _apply_lp_schedule_to_decode_result(
    decode_result: Dict[str, Any],
    lp_result: FixedTimingLPResult,
    data: Dict[str, Any],
) -> Dict[str, Any]:
    updated = deepcopy(decode_result)
    updated["timing_mode"] = "lp"
    updated["timing_lp"] = _timing_lp_result_to_dict(lp_result)

    schedule_details = deepcopy(updated.get("schedule_details") or {})
    num_total_tasks = int(len(data.get("task_to_target", [])))

    base_start = schedule_details.get("task_start_times")
    if base_start is None or len(base_start) != num_total_tasks:
        task_start_times = [-1.0] * num_total_tasks
    else:
        task_start_times = [float(v) for v in base_start]

    base_completion = schedule_details.get("task_completion_times")
    if base_completion is None or len(base_completion) != num_total_tasks:
        task_completion_times = [-1.0] * num_total_tasks
    else:
        task_completion_times = [float(v) for v in base_completion]

    base_arrival = schedule_details.get("task_arrival_times")
    if base_arrival is None or len(base_arrival) != num_total_tasks:
        task_arrival_times = [-1.0] * num_total_tasks
    else:
        task_arrival_times = [float(v) for v in base_arrival]

    for task_1b, start_t in lp_result.task_start_times.items():
        task_idx = int(task_1b) - 1
        task_start_times[task_idx] = float(start_t)
    for task_1b, completion_t in lp_result.task_completion_times.items():
        task_idx = int(task_1b) - 1
        task_completion_times[task_idx] = float(completion_t)

    uav_paths = schedule_details.get("uav_paths") or {}
    uav_departure_times = dict(schedule_details.get("uav_departure_times") or {})
    uav_return_info = dict(schedule_details.get("uav_return_info") or {})
    flight_time_matrix = updated.get("flight_time_matrix")
    if flight_time_matrix is None:
        flight_time_matrix = schedule_details.get("flight_time_matrix")

    for uav_id, departure in lp_result.uav_departure_times.items():
        uav_departure_times[int(uav_id)] = float(departure)
    for uav_id, return_t in lp_result.uav_return_times.items():
        uav_return_info[int(uav_id)] = {"status": "Success", "return_time": float(return_t)}

    if flight_time_matrix is not None:
        for raw_uav, route in uav_paths.items():
            uav_idx = int(raw_uav)
            route_list = list(route)
            if not route_list:
                continue
            uav_id = uav_idx + 1
            departure = float(uav_departure_times.get(uav_id, 0.0))
            prev_node = 0
            prev_completion = departure
            for task_idx in route_list:
                node = int(task_idx) + 1
                arrival = prev_completion + float(flight_time_matrix[uav_idx, prev_node, node])
                task_arrival_times[int(task_idx)] = float(arrival)
                prev_node = node
                prev_completion = float(task_completion_times[int(task_idx)])

    schedule_details["task_start_times"] = task_start_times
    schedule_details["task_completion_times"] = task_completion_times
    schedule_details["task_arrival_times"] = task_arrival_times
    schedule_details["uav_departure_times"] = uav_departure_times
    schedule_details["uav_return_info"] = uav_return_info
    schedule_details["timing_mode"] = "lp"
    schedule_details["timing_lp"] = _timing_lp_result_to_dict(lp_result)
    updated["schedule_details"] = schedule_details
    updated["is_feasible"] = True
    updated["violation"] = None
    return updated


def _build_lp_infeasible_decode_result(
    decode_result: Dict[str, Any],
    lp_result: FixedTimingLPResult,
) -> Dict[str, Any]:
    updated = deepcopy(decode_result)
    warnings = list(updated.get("warnings") or [])
    warnings.append("timing_lp_infeasible_after_decoder_feasible")
    updated["warnings"] = warnings
    updated["timing_mode"] = "lp"
    updated["timing_lp"] = _timing_lp_result_to_dict(lp_result)
    updated["is_feasible"] = False
    updated["violation"] = {
        "type": "TIMING_LP_INFEASIBLE_AFTER_DECODER_FEASIBLE",
        "detail": {
            "message": lp_result.message,
            "status": lp_result.status,
            "warnings": list(lp_result.warnings),
        },
    }
    return updated


def evaluate_chromosome(
    encoding,
    data,
    flight_time_matrix=None,
    H=3600.0,
    M_str=9999.0,
    alpha_tw=10.0,
    alpha_endurance=100.0,
    alpha_horizon=100.0,
    decode_result=None,
    timing_mode="earliest",
    helper=None,
    timing_lp_tol=1e-6,
    timing_lp_backend="scipy",
    timing_lp_verbose=False,
):
    """
    Evaluate one chromosome and return a structured, lexicographic-ready object.

    Comparison policy encoded by rank_key (larger is better):
      - feasible dominates infeasible;
      - feasible: maximize primary_obj, then minimize secondary_obj;
      - infeasible: compare structural infeasibility key
        (class severity, normalized violation vector, taskset UB, selected reward).
    """
    if decode_result is None:
        decode_result = translate_encoding(
            encoding,
            data,
            flight_time_matrix=flight_time_matrix,
            H=H,
        )

    if timing_mode not in {"earliest", "lp"}:
        raise ValueError(f"Unsupported timing_mode: {timing_mode}")

    if not isinstance(decode_result, dict):
        decode_result = dict(decode_result)
    decode_result = deepcopy(decode_result)
    decode_result["timing_mode"] = timing_mode
    if flight_time_matrix is not None:
        decode_result["flight_time_matrix"] = flight_time_matrix

    is_feasible = bool(decode_result.get('is_feasible', False))
    if timing_mode == "lp" and is_feasible:
        lp_result = solve_fixed_structure_timing_lp(
            encoding,
            data,
            helper=helper,
            H=H,
            flight_time_matrix=flight_time_matrix,
            tol=timing_lp_tol,
            backend=timing_lp_backend,
            verbose=timing_lp_verbose,
            decode_result=decode_result,
        )
        if lp_result.feasible:
            decode_result = _apply_lp_schedule_to_decode_result(
                decode_result=decode_result,
                lp_result=lp_result,
                data=data,
            )
        else:
            decode_result = _build_lp_infeasible_decode_result(
                decode_result=decode_result,
                lp_result=lp_result,
            )
        is_feasible = bool(decode_result.get("is_feasible", False))

    if is_feasible:
        schedule_details = decode_result.get('schedule_details', {})
        timing_lp_info = decode_result.get("timing_lp") or {}
        if timing_mode == "lp" and timing_lp_info.get("feasible", False):
            primary_obj = float(timing_lp_info["primary_obj"])
            secondary_obj = float(timing_lp_info["secondary_obj"])
        else:
            primary_obj = float(compute_objective(encoding, data, schedule_details))
            secondary_obj = float(compute_secondary_objective(schedule_details))
        rank_key = build_rank_key(
            feasible=True,
            primary_obj=primary_obj,
            secondary_obj=secondary_obj,
            violation_value=0.0,
        )
        violation_type = None
        violation_value = 0.0
        first_violation_type = None
        first_violation_value = 0.0
        violation_vector = None
        infeasibility_class = None
        infeasibility_severity = 0.0
        normalized_violation = 0.0
        taskset_upper_bound = None
        selected_reward = None
        selected_task_count = int(sum(1 for v in encoding[0] if int(v) == 1))
        carrier_key = None
        fitness = primary_obj
    else:
        fit_val, _ = _evaluate_fitness_from_decode_result(
            encoding,
            data,
            decode_result,
            H=H,
            M_str=M_str,
            alpha_tw=alpha_tw,
            alpha_endurance=alpha_endurance,
            alpha_horizon=alpha_horizon,
        )
        violation = decode_result.get('violation') or {}
        violation_type = str(violation.get('type', 'UNKNOWN'))
        raw_violation_value = float(max(0.0, -float(fit_val)))
        infeasible_meta = _build_infeasible_metadata(
            encoding=encoding,
            data=data,
            decode_result=decode_result,
            violation_type=violation_type,
            violation_value=raw_violation_value,
            H=H,
            flight_time_matrix=flight_time_matrix,
        )
        first_violation_type = str(infeasible_meta["first_violation_type"])
        first_violation_value = float(infeasible_meta["first_violation_value"])
        violation_vector = dict(infeasible_meta["violation_vector"])
        violation_value = float(first_violation_value)
        infeasibility_class = str(infeasible_meta["infeasibility_class"])
        infeasibility_severity = float(infeasible_meta["infeasibility_severity"])
        normalized_violation = float(infeasible_meta["normalized_violation"])
        taskset_upper_bound = float(infeasible_meta["taskset_upper_bound"])
        selected_reward = float(infeasible_meta["selected_reward"])
        selected_task_count = int(infeasible_meta["selected_task_count"])
        carrier_key = str(infeasible_meta["carrier_key"])
        rank_key = build_rank_key(
            feasible=False,
            primary_obj=None,
            secondary_obj=None,
            violation_value=violation_value,
            infeasibility_severity=infeasibility_severity,
            normalized_violation=normalized_violation,
            taskset_upper_bound=taskset_upper_bound,
            selected_reward=selected_reward,
        )
        primary_obj = None
        secondary_obj = None
        # Keep legacy scalar for logging only; infeasible comparison must rely on rank_key.
        fitness = float(-1e12 - normalized_violation)

    return EvaluatedChromosome(
        chrom=encoding,
        feasible=is_feasible,
        primary_obj=primary_obj,
        secondary_obj=secondary_obj,
        rank_key=rank_key,
        decode_result=decode_result,
        violation_type=violation_type,
        violation_value=violation_value,
        first_violation_type=first_violation_type,
        first_violation_value=first_violation_value,
        violation_vector=violation_vector,
        infeasibility_class=infeasibility_class,
        infeasibility_severity=infeasibility_severity,
        normalized_violation=normalized_violation,
        taskset_upper_bound=taskset_upper_bound,
        selected_reward=selected_reward,
        selected_task_count=selected_task_count,
        carrier_key=carrier_key,
        fitness=float(fitness),
    )


def evaluate_fitness(
    encoding,
    data,
    flight_time_matrix=None,
    H=3600.0,
    M_str=9999.0,
    alpha_tw=10.0,
    alpha_endurance=100.0,
    alpha_horizon=100.0,
    decode_result=None,
    return_structured=False,
    timing_mode="earliest",
    helper=None,
    timing_lp_tol=1e-6,
    timing_lp_backend="scipy",
    timing_lp_verbose=False,
):
    """
    Backward-compatible fitness wrapper.

    Default return is legacy tuple:
      (fitness_scalar, feasible_flag_int)
    Set return_structured=True to receive EvaluatedChromosome.
    """
    evaluated = evaluate_chromosome(
        encoding,
        data,
        flight_time_matrix=flight_time_matrix,
        H=H,
        M_str=M_str,
        alpha_tw=alpha_tw,
        alpha_endurance=alpha_endurance,
        alpha_horizon=alpha_horizon,
        decode_result=decode_result,
        timing_mode=timing_mode,
        helper=helper,
        timing_lp_tol=timing_lp_tol,
        timing_lp_backend=timing_lp_backend,
        timing_lp_verbose=timing_lp_verbose,
    )
    if return_structured:
        return evaluated
    return evaluated.fitness, int(evaluated.feasible)
