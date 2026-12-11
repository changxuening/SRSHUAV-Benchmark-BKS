import math
import re
from typing import Any, Dict, Iterable, List, Tuple


_X_VAR_PATTERN = re.compile(r"^x_(\d+)_(\d+)$")
_Y_VAR_PATTERN = re.compile(r"^y_(\d+)_(\d+)_(\d+)$")
_C_VAR_PATTERN = re.compile(r"^c_(\d+)_(\d+)$")


def reconstruct_A_from_exact_nonzero(
    T: Iterable[Any],
    nonzero_values: Dict[str, Any],
    helper: Any,
    data: Dict[str, Any],
    threshold: float = 0.5,
) -> List[int]:
    """
    Reconstruct the assignment layer A from exact MILP nonzero values.

    Args:
        T: Fixed task-selection vector used by the exact solve.
        nonzero_values: Exact-solver nonzero variable dictionary.
        helper: Helper object that provides build_active_tasks(T) in canonical order.
        data: Problem data dict (must contain matrix_task_uav_feasible and target_rewards).
        threshold: Variables with value > threshold are treated as selected.

    Returns:
        A list of 1-based UAV ids in canonical active-task order.

    Raises:
        ValueError: If exact output is malformed or inconsistent.
    """
    if not isinstance(nonzero_values, dict):
        raise ValueError("nonzero_values must be a dict of exact variable values.")

    try:
        thr = float(threshold)
    except Exception as exc:
        raise ValueError(f"threshold must be numeric, got {threshold!r}.") from exc
    if not (0.0 <= thr < 1.0):
        raise ValueError(f"threshold must satisfy 0.0 <= threshold < 1.0, got {thr}.")

    if not hasattr(helper, "build_active_tasks"):
        raise ValueError("helper must provide build_active_tasks(T) for canonical task order.")

    T_list = [int(v) for v in T]
    if any(v not in (0, 1) for v in T_list):
        raise ValueError("T must be a binary task-selection vector.")

    rewards = data.get("target_rewards")
    if rewards is None:
        raise ValueError("data is missing target_rewards.")
    if len(T_list) != len(rewards):
        raise ValueError(
            f"T length mismatch: expected {len(rewards)} from data['target_rewards'], got {len(T_list)}."
        )

    feasibility = data.get("matrix_task_uav_feasible")
    if feasibility is None:
        raise ValueError("data is missing matrix_task_uav_feasible.")

    try:
        num_tasks, num_uavs = feasibility.shape
    except Exception as exc:
        raise ValueError("data['matrix_task_uav_feasible'] must be a 2D matrix.") from exc

    active_tasks = list(helper.build_active_tasks(T_list))
    active_set = set(active_tasks)

    assigned_uav_by_task: Dict[int, int] = {}
    for var_name, raw_val in nonzero_values.items():
        if not isinstance(var_name, str):
            continue
        match = _X_VAR_PATTERN.match(var_name)
        if not match:
            continue

        try:
            value = float(raw_val)
        except Exception as exc:
            raise ValueError(
                f"Malformed exact output: variable {var_name!r} has non-numeric value {raw_val!r}."
            ) from exc
        if value <= thr:
            continue

        task_1b = int(match.group(1))
        uav_1b = int(match.group(2))
        task_idx = task_1b - 1
        uav_idx = uav_1b - 1

        if not (0 <= task_idx < num_tasks):
            raise ValueError(
                f"Malformed exact output: {var_name} references task index {task_1b} outside 1..{num_tasks}."
            )
        if not (0 <= uav_idx < num_uavs):
            raise ValueError(
                f"Malformed exact output: {var_name} references UAV index {uav_1b} outside 1..{num_uavs}."
            )
        if task_idx not in active_set:
            raise ValueError(
                f"Malformed exact output: {var_name} assigns inactive task {task_1b} under input T."
            )

        prev = assigned_uav_by_task.get(task_idx)
        if prev is not None and prev != uav_1b:
            raise ValueError(
                f"Malformed exact output: task {task_1b} has multiple UAV assignments ({prev}, {uav_1b})."
            )
        assigned_uav_by_task[task_idx] = uav_1b

    missing_tasks = [g_idx + 1 for g_idx in active_tasks if g_idx not in assigned_uav_by_task]
    if missing_tasks:
        raise ValueError(
            f"Malformed exact output: missing assignment for active tasks {missing_tasks}."
        )

    incompatible = []
    for g_idx, uav_1b in assigned_uav_by_task.items():
        uav_idx = uav_1b - 1
        if int(feasibility[g_idx, uav_idx]) != 1:
            incompatible.append((g_idx + 1, uav_1b))
    if incompatible:
        raise ValueError(
            f"Malformed exact output: incompatible assignments detected {incompatible}."
        )

    A = [assigned_uav_by_task[g_idx] for g_idx in active_tasks]
    if len(A) != len(active_tasks):
        raise ValueError(
            f"Reconstruction failed: len(A)={len(A)} does not match active task count {len(active_tasks)}."
        )
    return A


def reconstruct_routes_from_exact_nonzero(
    nonzero_values: Dict[str, Any],
    data: Dict[str, Any],
    threshold: float = 0.5,
) -> Dict[int, List[int]]:
    """
    Reconstruct per-UAV task routes from exact MILP nonzero arc variables.

    Args:
        nonzero_values: Exact-solver nonzero variable dictionary.
        data: Problem data dict (must contain matrix_task_uav_feasible and uav_costs).
        threshold: Variables with value > threshold are treated as selected.

    Returns:
        Dict[uav_id_1based, List[global_task_idx_0based]] in deterministic UAV order.

    Raises:
        ValueError: If route arcs are malformed or inconsistent.
    """
    if not isinstance(nonzero_values, dict):
        raise ValueError("nonzero_values must be a dict of exact variable values.")

    try:
        thr = float(threshold)
    except Exception as exc:
        raise ValueError(f"threshold must be numeric, got {threshold!r}.") from exc
    if not (0.0 <= thr < 1.0):
        raise ValueError(f"threshold must satisfy 0.0 <= threshold < 1.0, got {thr}.")

    feasibility = data.get("matrix_task_uav_feasible")
    if feasibility is None:
        raise ValueError("data is missing matrix_task_uav_feasible.")
    try:
        num_tasks = int(feasibility.shape[0])
    except Exception as exc:
        raise ValueError("data['matrix_task_uav_feasible'] must be a 2D matrix.") from exc

    uav_costs = data.get("uav_costs")
    if uav_costs is None:
        raise ValueError("data is missing uav_costs.")
    num_uavs = len(uav_costs)

    depot_start = 0
    depot_end = num_tasks + 1
    arcs_by_uav: Dict[int, List[Tuple[int, int]]] = {k + 1: [] for k in range(num_uavs)}

    for var_name, raw_val in nonzero_values.items():
        if not isinstance(var_name, str):
            continue
        match = _Y_VAR_PATTERN.match(var_name)
        if not match:
            continue

        try:
            value = float(raw_val)
        except Exception as exc:
            raise ValueError(
                f"Malformed exact output: variable {var_name!r} has non-numeric value {raw_val!r}."
            ) from exc
        if value <= thr:
            continue

        from_node = int(match.group(1))
        to_node = int(match.group(2))
        uav_1b = int(match.group(3))

        if not (1 <= uav_1b <= num_uavs):
            raise ValueError(
                f"Malformed exact output: {var_name} references UAV index {uav_1b} outside 1..{num_uavs}."
            )
        if not (depot_start <= from_node <= depot_end):
            raise ValueError(
                f"Malformed exact output: {var_name} has from-node {from_node} outside 0..{depot_end}."
            )
        if not (depot_start <= to_node <= depot_end):
            raise ValueError(
                f"Malformed exact output: {var_name} has to-node {to_node} outside 0..{depot_end}."
            )
        if from_node == to_node:
            raise ValueError(f"Malformed exact output: self-loop arc {var_name} is not allowed.")
        if to_node == depot_start:
            raise ValueError(f"Malformed exact output: arc {var_name} enters depot-start node 0.")
        if from_node == depot_end:
            raise ValueError(
                f"Malformed exact output: arc {var_name} leaves depot-end node {depot_end}."
            )
        if from_node == depot_start and to_node == depot_end:
            raise ValueError(
                f"Malformed exact output: direct depot arc {var_name} (0->{depot_end}) is invalid."
            )

        arcs_by_uav[uav_1b].append((from_node, to_node))

    routes_by_uav: Dict[int, List[int]] = {}
    route_uav_by_task: Dict[int, int] = {}

    for uav_1b in range(1, num_uavs + 1):
        arcs = arcs_by_uav[uav_1b]
        succ: Dict[int, int] = {}
        pred: Dict[int, int] = {}
        for from_node, to_node in arcs:
            prev_succ = succ.get(from_node)
            if prev_succ is not None and prev_succ != to_node:
                raise ValueError(
                    f"Malformed exact output: UAV {uav_1b} has multiple successors from node {from_node}."
                )
            succ[from_node] = to_node

            prev_pred = pred.get(to_node)
            if prev_pred is not None and prev_pred != from_node:
                raise ValueError(
                    f"Malformed exact output: UAV {uav_1b} has multiple predecessors into node {to_node}."
                )
            pred[to_node] = from_node

        if depot_start not in succ:
            if arcs:
                raise ValueError(
                    f"Malformed exact output: UAV {uav_1b} has selected arcs but no path starting from node 0."
                )
            routes_by_uav[uav_1b] = []
            continue

        route_tasks: List[int] = []
        traversed_arcs: List[Tuple[int, int]] = []
        visited_nodes = {depot_start}
        current = depot_start

        while True:
            next_node = succ.get(current)
            if next_node is None:
                raise ValueError(
                    f"Malformed exact output: UAV {uav_1b} route is broken at node {current}."
                )
            traversed_arcs.append((current, next_node))
            if next_node == depot_end:
                break
            if next_node in visited_nodes:
                raise ValueError(
                    f"Malformed exact output: UAV {uav_1b} route contains a cycle at node {next_node}."
                )
            if not (1 <= next_node <= num_tasks):
                raise ValueError(
                    f"Malformed exact output: UAV {uav_1b} route reaches invalid task node {next_node}."
                )
            visited_nodes.add(next_node)
            route_tasks.append(next_node - 1)
            current = next_node

        if len(traversed_arcs) != len(arcs):
            raise ValueError(
                f"Malformed exact output: UAV {uav_1b} has disconnected arcs not on depot path."
            )

        for task_idx in route_tasks:
            prev_uav = route_uav_by_task.get(task_idx)
            if prev_uav is not None and prev_uav != uav_1b:
                raise ValueError(
                    f"Malformed exact output: task {task_idx + 1} appears on multiple UAV routes ({prev_uav}, {uav_1b})."
                )
            route_uav_by_task[task_idx] = uav_1b

        routes_by_uav[uav_1b] = route_tasks

    # Validate assignment consistency from x_j_k, but do not use x for route reconstruction.
    x_assigned_uav_by_task: Dict[int, int] = {}
    for var_name, raw_val in nonzero_values.items():
        if not isinstance(var_name, str):
            continue
        match = _X_VAR_PATTERN.match(var_name)
        if not match:
            continue

        try:
            value = float(raw_val)
        except Exception as exc:
            raise ValueError(
                f"Malformed exact output: variable {var_name!r} has non-numeric value {raw_val!r}."
            ) from exc
        if value <= thr:
            continue

        task_1b = int(match.group(1))
        uav_1b = int(match.group(2))
        task_idx = task_1b - 1
        if not (0 <= task_idx < num_tasks):
            raise ValueError(
                f"Malformed exact output: {var_name} references task index {task_1b} outside 1..{num_tasks}."
            )
        if not (1 <= uav_1b <= num_uavs):
            raise ValueError(
                f"Malformed exact output: {var_name} references UAV index {uav_1b} outside 1..{num_uavs}."
            )
        prev = x_assigned_uav_by_task.get(task_idx)
        if prev is not None and prev != uav_1b:
            raise ValueError(
                f"Malformed exact output: task {task_1b} has multiple x-assignments ({prev}, {uav_1b})."
            )
        x_assigned_uav_by_task[task_idx] = uav_1b

    for task_idx, uav_1b in route_uav_by_task.items():
        x_uav = x_assigned_uav_by_task.get(task_idx)
        if x_uav != uav_1b:
            raise ValueError(
                f"Malformed exact output: route assignment mismatch for task {task_idx + 1} (route UAV={uav_1b}, x UAV={x_uav})."
            )
    for task_idx, uav_1b in x_assigned_uav_by_task.items():
        route_uav = route_uav_by_task.get(task_idx)
        if route_uav != uav_1b:
            raise ValueError(
                f"Malformed exact output: x-assigned task {task_idx + 1} on UAV {uav_1b} is missing from reconstructed route."
            )

    return routes_by_uav


def reconstruct_P_from_exact_schedule(
    T: Iterable[Any],
    A_info: Any,
    route_info: Any,
    nonzero_values: Dict[str, Any],
    helper: Any,
    data: Dict[str, Any],
    threshold: float = 0.5,
) -> List[int]:
    """
    Reconstruct a deterministic occurrence-based priority sequence P from exact results.

    Sorting key for active tasks:
      (start_time, uav_id, route_position, global_task_idx)
    where start_time is recovered from c_j_k - p_jk.
    """
    if not isinstance(nonzero_values, dict):
        raise ValueError("nonzero_values must be a dict of exact variable values.")
    if not hasattr(helper, "build_active_tasks"):
        raise ValueError("helper must provide build_active_tasks(T).")

    try:
        thr = float(threshold)
    except Exception as exc:
        raise ValueError(f"threshold must be numeric, got {threshold!r}.") from exc
    if not (0.0 <= thr < 1.0):
        raise ValueError(f"threshold must satisfy 0.0 <= threshold < 1.0, got {thr}.")

    rewards = data.get("target_rewards")
    if rewards is None:
        raise ValueError("data is missing target_rewards.")
    num_targets = len(rewards)

    proc_matrix = data.get("matrix_proce_time")
    if proc_matrix is None:
        raise ValueError("data is missing matrix_proce_time.")
    feas_matrix = data.get("matrix_task_uav_feasible")
    if feas_matrix is None:
        raise ValueError("data is missing matrix_task_uav_feasible.")
    try:
        num_tasks, num_uavs = feas_matrix.shape
    except Exception as exc:
        raise ValueError("data['matrix_task_uav_feasible'] must be a 2D matrix.") from exc

    T_list = [int(v) for v in T]
    if len(T_list) != num_targets:
        raise ValueError(f"T length mismatch: expected {num_targets}, got {len(T_list)}.")
    if any(v not in (0, 1) for v in T_list):
        raise ValueError("T must be a binary task-selection vector.")

    active_tasks = list(helper.build_active_tasks(T_list))
    active_set = set(active_tasks)

    # Build global task -> target id (1-based) mapping.
    global_to_target: Dict[int, int] = {}
    target_to_tasks_map = getattr(helper, "target_to_tasks_map", None)
    if isinstance(target_to_tasks_map, dict) and target_to_tasks_map:
        for tid_raw, task_list in target_to_tasks_map.items():
            tid = int(tid_raw)
            for g_idx_raw in task_list:
                g_idx = int(g_idx_raw)
                prev = global_to_target.get(g_idx)
                if prev is not None and prev != tid:
                    raise ValueError(
                        f"helper.target_to_tasks_map is inconsistent: task {g_idx + 1} maps to multiple targets ({prev}, {tid})."
                    )
                global_to_target[g_idx] = tid
    else:
        chains = data.get("target_task_chains")
        if chains is None:
            raise ValueError(
                "Cannot derive global task -> target mapping: missing helper.target_to_tasks_map and data['target_task_chains']."
            )
        g_counter = 0
        for tid in range(1, num_targets + 1):
            chain_len = len(chains[tid - 1])
            for _ in range(chain_len):
                global_to_target[g_counter] = tid
                g_counter += 1
        if g_counter != num_tasks:
            raise ValueError(
                f"target_task_chains implied {g_counter} tasks, but feasibility matrix has {num_tasks}."
            )

    # Normalize A_info into assignment_by_task[global_task_idx] = uav_id_1based.
    A_seq = A_info
    if isinstance(A_info, dict):
        if "A" in A_info:
            A_seq = A_info.get("A")
        elif "assignment" in A_info:
            A_seq = A_info.get("assignment")

    if not isinstance(A_seq, (list, tuple)):
        raise ValueError("A_info must be an assignment list (or dict containing key 'A'/'assignment').")
    if len(A_seq) != len(active_tasks):
        raise ValueError(
            f"A length mismatch: len(A)={len(A_seq)} but active task count is {len(active_tasks)}."
        )

    assignment_by_task: Dict[int, int] = {}
    for pos, g_idx in enumerate(active_tasks):
        uav_1b = int(A_seq[pos])
        if not (1 <= uav_1b <= num_uavs):
            raise ValueError(
                f"Invalid UAV id {uav_1b} at A[{pos}] for task {g_idx + 1}; expected 1..{num_uavs}."
            )
        if int(feas_matrix[g_idx, uav_1b - 1]) != 1:
            raise ValueError(
                f"Incompatible assignment in A: task {g_idx + 1} cannot be served by UAV {uav_1b}."
            )
        assignment_by_task[g_idx] = uav_1b

    # Normalize route_info into route_uav_by_task and route_pos_by_task.
    if not isinstance(route_info, dict):
        raise ValueError("route_info must be a dict: {uav_id_1based: [global_task_idx_0based, ...]}.")

    route_uav_by_task: Dict[int, int] = {}
    route_pos_by_task: Dict[int, int] = {}
    for uav_key in sorted(route_info.keys(), key=lambda x: int(x)):
        uav_1b = int(uav_key)
        if not (1 <= uav_1b <= num_uavs):
            raise ValueError(f"route_info contains invalid UAV id {uav_1b}; expected 1..{num_uavs}.")
        task_seq = route_info[uav_key]
        if not isinstance(task_seq, (list, tuple)):
            raise ValueError(f"route_info[{uav_key!r}] must be a list/tuple of global task indices.")
        for pos, g_idx_raw in enumerate(task_seq):
            g_idx = int(g_idx_raw)
            if not (0 <= g_idx < num_tasks):
                raise ValueError(
                    f"route_info for UAV {uav_1b} contains invalid task index {g_idx + 1}; expected 1..{num_tasks}."
                )
            prev_uav = route_uav_by_task.get(g_idx)
            if prev_uav is not None and prev_uav != uav_1b:
                raise ValueError(
                    f"route_info is inconsistent: task {g_idx + 1} appears on multiple UAV routes ({prev_uav}, {uav_1b})."
                )
            route_uav_by_task[g_idx] = uav_1b
            route_pos_by_task[g_idx] = pos

    # Recover start time from c_j_k - p_jk.
    start_by_task: Dict[int, float] = {}
    c_uav_by_task: Dict[int, int] = {}
    for var_name, raw_val in nonzero_values.items():
        if not isinstance(var_name, str):
            continue
        match = _C_VAR_PATTERN.match(var_name)
        if not match:
            continue
        try:
            c_val = float(raw_val)
        except Exception as exc:
            raise ValueError(
                f"Malformed exact output: variable {var_name!r} has non-numeric value {raw_val!r}."
            ) from exc
        if c_val <= thr:
            continue

        task_1b = int(match.group(1))
        uav_1b = int(match.group(2))
        g_idx = task_1b - 1
        u_idx = uav_1b - 1
        if not (0 <= g_idx < num_tasks):
            raise ValueError(
                f"Malformed exact output: {var_name} references task index {task_1b} outside 1..{num_tasks}."
            )
        if not (0 <= u_idx < num_uavs):
            raise ValueError(
                f"Malformed exact output: {var_name} references UAV index {uav_1b} outside 1..{num_uavs}."
            )
        if g_idx not in active_set:
            raise ValueError(
                f"Malformed exact output: {var_name} references inactive task {task_1b} under T."
            )

        prev_uav = c_uav_by_task.get(g_idx)
        if prev_uav is not None and prev_uav != uav_1b:
            raise ValueError(
                f"Malformed exact output: task {task_1b} has multiple c_j_k UAV bindings ({prev_uav}, {uav_1b})."
            )
        c_uav_by_task[g_idx] = uav_1b

        p_val = float(proc_matrix[g_idx, u_idx])
        start_val = c_val - p_val
        if not math.isfinite(start_val):
            raise ValueError(
                f"Malformed exact output: non-finite start time for task {task_1b} from {var_name}."
            )
        start_by_task[g_idx] = start_val

    # Build sortable records for active tasks and validate route/A/c consistency.
    sortable_records: List[Tuple[float, int, int, int]] = []
    for g_idx in active_tasks:
        uav_1b = assignment_by_task[g_idx]
        route_uav = route_uav_by_task.get(g_idx)
        if route_uav is None:
            raise ValueError(f"route_info missing active task {g_idx + 1}.")
        if route_uav != uav_1b:
            raise ValueError(
                f"A/route mismatch for task {g_idx + 1}: A assigns UAV {uav_1b}, route has UAV {route_uav}."
            )

        c_uav = c_uav_by_task.get(g_idx)
        if c_uav is None:
            raise ValueError(f"nonzero_values missing c_j_k above threshold for active task {g_idx + 1}.")
        if c_uav != uav_1b:
            raise ValueError(
                f"A/c mismatch for task {g_idx + 1}: A assigns UAV {uav_1b}, c_j_k uses UAV {c_uav}."
            )

        route_pos = route_pos_by_task[g_idx]
        start_val = start_by_task[g_idx]
        sortable_records.append((start_val, uav_1b, route_pos, g_idx))

    # Stable canonical ordering: (start_time, uav_id, route_position, global_task_idx).
    ordered_records = sorted(sortable_records, key=lambda x: (x[0], x[1], x[2], x[3]))
    ordered_global_tasks = [rec[3] for rec in ordered_records]

    # Determinism sanity check under repeated sorting on the same records.
    ordered_records_repeat = sorted(sortable_records, key=lambda x: (x[0], x[1], x[2], x[3]))
    if [rec[3] for rec in ordered_records_repeat] != ordered_global_tasks:
        raise ValueError("Priority reconstruction is non-deterministic on repeated sorting.")

    # Convert task order to occurrence-based target sequence P.
    P: List[int] = []
    for g_idx in ordered_global_tasks:
        tid = global_to_target.get(g_idx)
        if tid is None:
            raise ValueError(f"Cannot map global task {g_idx + 1} to target id.")
        P.append(int(tid))

    # Validation: P length and per-target occurrence counts.
    if len(P) != len(active_tasks):
        raise ValueError(
            f"Reconstruction failed: len(P)={len(P)} does not match active task count {len(active_tasks)}."
        )

    chains = data.get("target_task_chains")
    if chains is None:
        raise ValueError("data is missing target_task_chains.")

    actual_counts: Dict[int, int] = {tid: 0 for tid in range(1, num_targets + 1)}
    for tid in P:
        if tid < 1 or tid > num_targets:
            raise ValueError(f"Reconstruction failed: P contains invalid target id {tid}.")
        actual_counts[tid] += 1

    for tid in range(1, num_targets + 1):
        expected = len(chains[tid - 1]) if T_list[tid - 1] == 1 else 0
        if actual_counts.get(tid, 0) != expected:
            raise ValueError(
                f"Reconstruction failed: target {tid} appears {actual_counts.get(tid, 0)} times in P, expected {expected}."
            )

    return P


def reconstruct_chromosome_from_exact_result(
    T: Iterable[Any],
    normalized_exact_result: Dict[str, Any],
    helper: Any,
    data: Dict[str, Any],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Compose exact-result reconstruction path:
      exact nonzero -> A -> routes -> P
    using input T directly (never reconstruct T from z_i).

    Raises:
        ValueError: If exact result is unavailable or reconstruction is inconsistent.
    """
    if not isinstance(normalized_exact_result, dict):
        raise ValueError("normalized_exact_result must be a dict.")

    if not bool(normalized_exact_result.get("exact_available", False)):
        raise ValueError(
            "Exact result unavailable for reconstruction: normalized_exact_result['exact_available'] is False."
        )

    T_list = [int(v) for v in T]
    rewards = data.get("target_rewards")
    if rewards is None:
        raise ValueError("data is missing target_rewards.")
    num_targets = len(rewards)
    if len(T_list) != num_targets:
        raise ValueError(f"T length mismatch: expected {num_targets}, got {len(T_list)}.")
    if any(v not in (0, 1) for v in T_list):
        raise ValueError("T must be a binary task-selection vector.")

    # Optional consistency check against normalized payload; still always use input T.
    result_T = normalized_exact_result.get("T")
    if isinstance(result_T, list):
        try:
            result_T_norm = [int(v) for v in result_T]
        except Exception as exc:
            raise ValueError("normalized_exact_result['T'] exists but is not a valid binary vector.") from exc
        if result_T_norm != T_list:
            raise ValueError("Input T does not match normalized_exact_result['T']; refuse ambiguous reconstruction.")

    nonzero_values = normalized_exact_result.get("nonzero_values")
    if not isinstance(nonzero_values, dict):
        raise ValueError("normalized_exact_result must provide dict field 'nonzero_values' when exact_available=True.")

    A = reconstruct_A_from_exact_nonzero(
        T=T_list,
        nonzero_values=nonzero_values,
        helper=helper,
        data=data,
        threshold=threshold,
    )
    routes_by_uav = reconstruct_routes_from_exact_nonzero(
        nonzero_values=nonzero_values,
        data=data,
        threshold=threshold,
    )
    P = reconstruct_P_from_exact_schedule(
        T=T_list,
        A_info=A,
        route_info=routes_by_uav,
        nonzero_values=nonzero_values,
        helper=helper,
        data=data,
        threshold=threshold,
    )

    active_tasks = list(helper.build_active_tasks(T_list))
    if len(A) != len(active_tasks):
        raise ValueError(
            f"Reconstruction failed: len(A)={len(A)} does not match active task count {len(active_tasks)}."
        )
    if len(P) != len(active_tasks):
        raise ValueError(
            f"Reconstruction failed: len(P)={len(P)} does not match active task count {len(active_tasks)}."
        )

    route_tasks: List[int] = []
    for uav_1b in sorted(routes_by_uav.keys()):
        route_tasks.extend(routes_by_uav[uav_1b])
    if len(route_tasks) != len(active_tasks):
        raise ValueError(
            f"Reconstruction failed: total tasks in routes ({len(route_tasks)}) does not match active task count ({len(active_tasks)})."
        )
    if set(route_tasks) != set(active_tasks):
        raise ValueError("Reconstruction failed: route task set does not match active task set from T.")

    assignment_by_task = {g_idx: A[pos] for pos, g_idx in enumerate(active_tasks)}
    priority_counts: Dict[int, int] = {}
    for tid in P:
        priority_counts[tid] = priority_counts.get(tid, 0) + 1

    return {
        "T": T_list,
        "A": A,
        "P": P,
        "assignment_info": {
            "active_tasks": active_tasks,
            "num_active_tasks": len(active_tasks),
            "assignment_by_task": assignment_by_task,
        },
        "route_info": {
            "routes_by_uav": routes_by_uav,
            "total_route_tasks": len(route_tasks),
        },
        "priority_info": {
            "num_priority_entries": len(P),
            "target_occurrence_counts": priority_counts,
            "sort_key": "(start_time, uav_id, route_position, global_task_idx)",
        },
    }
