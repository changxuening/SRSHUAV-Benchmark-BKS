from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


Chromosome = Tuple[List[int], List[int], List[int]]


@dataclass(frozen=True)
class PProjection:
    pos_global_task: List[int]
    pos_assignment_idx: List[int]
    pos_uav: List[int]
    positions_by_uav: Dict[int, List[int]]
    positions_by_target: Dict[int, List[int]]


def build_p_projection(chrom: Chromosome, helper: Any) -> Optional[PProjection]:
    """
    Build the task/UAV projection induced by P under fixed (T, A).

    For each position p in P:
    - count the occurrence rank r of target P[p]
    - map it to the r-th subtask (global task index)
    - map that subtask to its fixed position in A
    - read the assigned UAV from A
    """
    T_cur, A_cur, P_cur = chrom
    active_tasks = helper.build_active_tasks(T_cur)
    if len(active_tasks) != len(A_cur) or len(active_tasks) != len(P_cur):
        return None

    global_to_apos = {g_idx: pos for pos, g_idx in enumerate(active_tasks)}
    occ = {tid: 0 for tid in range(1, len(T_cur) + 1)}

    pos_global_task: List[int] = [0] * len(P_cur)
    pos_assignment_idx: List[int] = [0] * len(P_cur)
    pos_uav: List[int] = [0] * len(P_cur)
    positions_by_uav: Dict[int, List[int]] = {}
    positions_by_target: Dict[int, List[int]] = {}

    for pos, tid in enumerate(P_cur):
        task_list = helper.target_to_tasks_map.get(tid)
        if not task_list:
            return None
        occ[tid] += 1
        occ_idx = occ[tid] - 1
        if occ_idx < 0 or occ_idx >= len(task_list):
            return None

        g_idx = task_list[occ_idx]
        a_pos = global_to_apos.get(g_idx)
        if a_pos is None or a_pos < 0 or a_pos >= len(A_cur):
            return None

        uav = A_cur[a_pos]
        pos_global_task[pos] = g_idx
        pos_assignment_idx[pos] = a_pos
        pos_uav[pos] = uav
        positions_by_uav.setdefault(uav, []).append(pos)
        positions_by_target.setdefault(tid, []).append(pos)

    return PProjection(
        pos_global_task=pos_global_task,
        pos_assignment_idx=pos_assignment_idx,
        pos_uav=pos_uav,
        positions_by_uav=positions_by_uav,
        positions_by_target=positions_by_target,
    )


def _has_same_uav_between(projection: PProjection, uav: int, left: int, right: int) -> bool:
    seq = projection.positions_by_uav.get(uav, [])
    idx = bisect_right(seq, left)
    return idx < len(seq) and seq[idx] < right


def is_neutral_adjacent_swap(projection: PProjection, P_seq: List[int], idx: int) -> bool:
    """
    Adjacent swap neutrality under the paper's definition:
    - same target id => trivial neutral
    - otherwise, different UAVs => neutral
    """
    if idx < 0 or idx >= len(P_seq) - 1:
        return True
    if P_seq[idx] == P_seq[idx + 1]:
        return True
    return projection.pos_uav[idx] != projection.pos_uav[idx + 1]


def is_neutral_two_swap(projection: PProjection, P_seq: List[int], i: int, j: int) -> bool:
    """
    Check whether a two-point swap preserves every vehicle's task sequence.

    Endpoint occurrences may change identity when an endpoint's customer
    repeats inside the interval. Compare the resulting subsequences in that
    case. Otherwise only the two endpoint tasks move.
    """
    n = len(P_seq)
    if n < 2 or i == j or i < 0 or j < 0 or i >= n or j >= n:
        return True
    if i > j:
        i, j = j, i
    if P_seq[i] == P_seq[j]:
        return True

    target_i, target_j = P_seq[i], P_seq[j]
    positions_i = projection.positions_by_target[target_i]
    positions_j = projection.positions_by_target[target_j]
    first_inner_i = bisect_right(positions_i, i)
    first_inner_j = bisect_right(positions_j, i)
    if ((first_inner_i < len(positions_i) and positions_i[first_inner_i] < j)
            or positions_j[first_inner_j] < j):
        indices_i = iter(positions_i[first_inner_i - 1:bisect_right(positions_i, j)])
        indices_j = iter(positions_j[first_inner_j:bisect_right(positions_j, j)])
        before = {}
        after = {}
        for pos in range(i, j + 1):
            before.setdefault(projection.pos_uav[pos], []).append(projection.pos_global_task[pos])
            target = target_j if pos == i else target_i if pos == j else P_seq[pos]
            source = next(indices_i) if target == target_i else next(indices_j) if target == target_j else pos
            after.setdefault(projection.pos_uav[source], []).append(projection.pos_global_task[source])
        return before == after

    uav_i = projection.pos_uav[i]
    uav_j = projection.pos_uav[j]
    if uav_i == uav_j:
        return False
    if _has_same_uav_between(projection, uav_i, i, j):
        return False
    if _has_same_uav_between(projection, uav_j, i, j):
        return False
    return True
