import random
from typing import Tuple, List, Dict, Any, Optional, Callable

from .fitness import evaluate_chromosome, EvaluatedChromosome, dominates
from .p_projection import build_p_projection, is_neutral_adjacent_swap, is_neutral_two_swap

Chromosome = Tuple[List[int], List[int], List[int]]


def _run_evaluator(
    chrom: Chromosome,
    data: Dict[str, Any],
    flight_time_matrix: Optional[Any],
    H: float,
    evaluator: Optional[Callable[[Chromosome], EvaluatedChromosome]] = None,
) -> EvaluatedChromosome:
    if evaluator is not None:
        return evaluator(chrom)
    return evaluate_chromosome(chrom, data, flight_time_matrix, H=H)


def swap_adjacent_P(chrom: Chromosome, idx: int) -> Chromosome:
    """
    Swap adjacent positions (idx, idx+1) in P.
    Return original chrom if length < 2 or idx out of range.
    """
    T, A, P = chrom
    if len(P) < 2 or idx < 0 or idx >= len(P) - 1:
        return chrom
    P_new = P[:]
    P_new[idx], P_new[idx + 1] = P_new[idx + 1], P_new[idx]
    return (T[:], A[:], P_new)


def swap_two_P(chrom: Chromosome, i: int, j: int) -> Chromosome:
    """
    Swap arbitrary positions i and j in P.
    Return original chrom if length < 2 or indices invalid/equal.
    """
    T, A, P = chrom
    n = len(P)
    if n < 2 or i == j or not (0 <= i < n and 0 <= j < n):
        return chrom
    P_new = P[:]
    P_new[i], P_new[j] = P_new[j], P_new[i]
    return (T[:], A[:], P_new)


def local_search_P(
    chrom: Chromosome,
    data: Dict[str, Any],
    helper: Any,
    flight_time_matrix: Optional[Any] = None,
    H: float = 3600.0,
    max_rounds: int = 20,
    max_pair_samples: int = 200,
    accept_infeasible: bool = False,
    stats: Optional[Dict[str, int]] = None,
    evaluator: Optional[Callable[[Chromosome], EvaluatedChromosome]] = None,
    neutral_filter_enabled: bool = True,
) -> EvaluatedChromosome:
    """
    Stochastic First Improvement on P only:
    1) Random order adjacent swaps, skip neutral moves, accept first improving neighbor.
    2) If none, sample two-point swaps, skip neutral moves, accept first improving neighbor.
    The neutral filter can be disabled for ablation while keeping the same neighborhood.
    Stops after max_rounds improvements or no improvement.
    返回 (染色体, fitness, feasible_flag)。
    """
    best_eval = _run_evaluator(chrom, data, flight_time_matrix, H=H, evaluator=evaluator)
    best = best_eval.chrom

    def _sample_pair_indices(n: int, sample_size: int) -> List[Tuple[int, int]]:
        total_pairs = n * (n - 1) // 2
        if total_pairs <= sample_size:
            pairs = [(i, j) for i in range(n - 1) for j in range(i + 1, n)]
            random.shuffle(pairs)
            return pairs

        seen = set()
        pairs: List[Tuple[int, int]] = []
        while len(pairs) < sample_size:
            i, j = random.sample(range(n), 2)
            if i > j:
                i, j = j, i
            key = (i, j)
            if key in seen:
                continue
            seen.add(key)
            pairs.append(key)
        return pairs

    rounds = 0
    while rounds < max_rounds:
        P_len = len(best[2])
        if P_len < 2:
            break
        projection = build_p_projection(best, helper)
        if projection is None:
            break

        improved = False

        # 1) Adjacent swaps (random order), skip neutral moves
        adj_indices = list(range(P_len - 1))
        random.shuffle(adj_indices)
        for idx in adj_indices:
            if stats is not None and neutral_filter_enabled:
                stats["neutral_checks"] = stats.get("neutral_checks", 0) + 1
            if neutral_filter_enabled and is_neutral_adjacent_swap(projection, best[2], idx):
                if stats is not None:
                    stats["neutral_skips"] = stats.get("neutral_skips", 0) + 1
                continue

            candidate = swap_adjacent_P(best, idx)
            if stats is not None:
                stats["moves_attempted"] = stats.get("moves_attempted", 0) + 1
                stats["sequencing_moves_attempted"] = stats.get("sequencing_moves_attempted", 0) + 1
            if accept_infeasible:
                cand_eval = _run_evaluator(candidate, data, flight_time_matrix, H=H, evaluator=evaluator)
                should_accept = dominates(cand_eval, best_eval)
            else:
                cand_eval = _run_evaluator(candidate, data, flight_time_matrix, H=H, evaluator=evaluator)
                should_accept = cand_eval.feasible and dominates(cand_eval, best_eval)

            if should_accept:
                if stats is not None:
                    stats["moves_accepted"] = stats.get("moves_accepted", 0) + 1
                    stats["sequencing_moves_accepted"] = stats.get("sequencing_moves_accepted", 0) + 1
                best_eval = cand_eval
                best = best_eval.chrom
                improved = True
                break  # first improvement in this neighborhood

        if improved:
            rounds += 1
            continue

        # 2) Two-point swaps (sampled), skip neutral moves
        if P_len >= 2:
            total_pairs = P_len * (P_len - 1) // 2
            if total_pairs > 0:
                sample_size = min(max_pair_samples, total_pairs)
                pair_samples = _sample_pair_indices(P_len, sample_size)
                for (i, j) in pair_samples:
                    if stats is not None and neutral_filter_enabled:
                        stats["neutral_checks"] = stats.get("neutral_checks", 0) + 1
                    if neutral_filter_enabled and is_neutral_two_swap(projection, best[2], i, j):
                        if stats is not None:
                            stats["neutral_skips"] = stats.get("neutral_skips", 0) + 1
                        continue

                    candidate = swap_two_P(best, i, j)
                    if stats is not None:
                        stats["moves_attempted"] = stats.get("moves_attempted", 0) + 1
                        stats["sequencing_moves_attempted"] = stats.get("sequencing_moves_attempted", 0) + 1
                    if accept_infeasible:
                        cand_eval = _run_evaluator(candidate, data, flight_time_matrix, H=H, evaluator=evaluator)
                        should_accept = dominates(cand_eval, best_eval)
                    else:
                        cand_eval = _run_evaluator(candidate, data, flight_time_matrix, H=H, evaluator=evaluator)
                        should_accept = cand_eval.feasible and dominates(cand_eval, best_eval)

                    if should_accept:
                        if stats is not None:
                            stats["moves_accepted"] = stats.get("moves_accepted", 0) + 1
                            stats["sequencing_moves_accepted"] = stats.get("sequencing_moves_accepted", 0) + 1
                        best_eval = cand_eval
                        best = best_eval.chrom
                        improved = True
                        break

        if not improved:
            break  # no improvement
        rounds += 1

    return best_eval

def used_uav_bundle_swap(
    chrom: Chromosome,
    data: Dict[str, Any],
    helper: Any,
    flight_time_matrix: Optional[Any] = None,
    H: float = 3600.0,
    mode: str = "first",
    accept_infeasible: bool = False,
    max_pairs: Optional[int] = None,
    ta_ub_fn: Optional[Callable[[List[int], List[int]], float]] = None,
    lb_infeasible_fn: Optional[Callable[[List[int], List[int], List[int]], bool]] = None,
    prescreen_stats: Optional[Dict[str, int]] = None,
    evaluator: Optional[Callable[[Chromosome], EvaluatedChromosome]] = None,
) -> EvaluatedChromosome:
    """
    Used-UAV Bundle Swap (partial swap):
    swap assignments between two used UAVs under feasibility constraints.
    T and P stay fixed; only A changes.
    """
    T, A, P = chrom
    base_eval = _run_evaluator(chrom, data, flight_time_matrix, H=H, evaluator=evaluator)
    base_feasible_primary = (
        float(base_eval.primary_obj)
        if base_eval.feasible and base_eval.primary_obj is not None
        else None
    )

    active_tasks = helper.build_active_tasks(T)
    if len(active_tasks) != len(A):
        return base_eval

    used_uavs = sorted(set(A))
    if len(used_uavs) < 2:
        return base_eval

    feasible_matrix = data["matrix_task_uav_feasible"]
    seen_A = {tuple(A)}

    def _bump(key: str) -> None:
        if prescreen_stats is None:
            return
        prescreen_stats[key] = prescreen_stats.get(key, 0) + 1

    def try_pair(u1: int, u2: int) -> Optional[Chromosome]:
        A_new = A[:]
        changed = False
        for pos, g_idx in enumerate(active_tasks):
            if A[pos] == u1:
                if feasible_matrix[g_idx][u2 - 1] == 1:
                    A_new[pos] = u2
                    changed = True
            elif A[pos] == u2:
                if feasible_matrix[g_idx][u1 - 1] == 1:
                    A_new[pos] = u1
                    changed = True
        if not changed:
            return None
        return (T[:], A_new, P[:])

    # First-improvement: try one random pair and accept only if improved.
    if mode == "first":
        u1, u2 = random.sample(used_uavs, 2)
        candidate = try_pair(u1, u2)
        if candidate is None:
            return base_eval
        cand_A = candidate[1]
        a_key = tuple(cand_A)
        if a_key in seen_A:
            _bump("dedup_skips")
            return base_eval
        seen_A.add(a_key)
        _bump("attempts")

        # Strict pre-screening for the feasible-improvement mode.
        if (not accept_infeasible) and ta_ub_fn is not None:
            ub_val = ta_ub_fn(T, cand_A)
            # Prune against local feasible primary objective only.
            if base_feasible_primary is not None and ub_val < base_feasible_primary:
                _bump("ub_prunes")
                return base_eval
        if (not accept_infeasible) and lb_infeasible_fn is not None:
            if lb_infeasible_fn(T, cand_A, active_tasks):
                _bump("lb_prunes")
                return base_eval

        _bump("evals")
        cand_eval = _run_evaluator(candidate, data, flight_time_matrix, H=H, evaluator=evaluator)
        if accept_infeasible:
            should_accept = dominates(cand_eval, base_eval)
        else:
            should_accept = cand_eval.feasible and dominates(cand_eval, base_eval)
        if should_accept:
            return cand_eval
        return base_eval

    # Best-improvement: evaluate all (or sampled) used-uav pairs.
    best_eval = base_eval

    pairs = []
    for i in range(len(used_uavs) - 1):
        for j in range(i + 1, len(used_uavs)):
            pairs.append((used_uavs[i], used_uavs[j]))

    if max_pairs is not None and len(pairs) > max_pairs:
        pairs = random.sample(pairs, max_pairs)

    for u1, u2 in pairs:
        candidate = try_pair(u1, u2)
        if candidate is None:
            continue
        cand_A = candidate[1]
        a_key = tuple(cand_A)
        if a_key in seen_A:
            _bump("dedup_skips")
            continue
        seen_A.add(a_key)
        _bump("attempts")

        # Strict pre-screening for the feasible-improvement mode.
        if (not accept_infeasible) and ta_ub_fn is not None:
            ub_val = ta_ub_fn(T, cand_A)
            best_feasible_primary = (
                float(best_eval.primary_obj)
                if best_eval.feasible and best_eval.primary_obj is not None
                else None
            )
            # Prune against local feasible primary objective only.
            if best_feasible_primary is not None and ub_val < best_feasible_primary:
                _bump("ub_prunes")
                continue
        if (not accept_infeasible) and lb_infeasible_fn is not None:
            if lb_infeasible_fn(T, cand_A, active_tasks):
                _bump("lb_prunes")
                continue

        _bump("evals")
        cand_eval = _run_evaluator(candidate, data, flight_time_matrix, H=H, evaluator=evaluator)
        if accept_infeasible:
            should_accept = dominates(cand_eval, best_eval)
        else:
            should_accept = cand_eval.feasible and dominates(cand_eval, best_eval)
        if should_accept:
            best_eval = cand_eval

    return best_eval


def relay_pattern_consolidation(
    chrom: Chromosome,
    data: Dict[str, Any],
    helper: Any,
    flight_time_matrix: Optional[Any] = None,
    H: float = 3600.0,
    accept_infeasible: bool = False,
    ta_ub_fn: Optional[Callable[[List[int], List[int]], float]] = None,
    lb_infeasible_fn: Optional[Callable[[List[int], List[int], List[int]], bool]] = None,
    prescreen_stats: Optional[Dict[str, int]] = None,
    evaluator: Optional[Callable[[Chromosome], EvaluatedChromosome]] = None,
) -> EvaluatedChromosome:
    """
    Relay-Pattern Consolidation:
    reduce handoffs inside each target's task chain by consolidating to the
    previous UAV when feasible. T and P stay fixed; only A changes.
    """
    T, A, P = chrom
    base_eval = _run_evaluator(chrom, data, flight_time_matrix, H=H, evaluator=evaluator)
    base_feasible_primary = (
        float(base_eval.primary_obj)
        if base_eval.feasible and base_eval.primary_obj is not None
        else None
    )

    active_tasks = helper.build_active_tasks(T)
    if len(active_tasks) != len(A):
        return base_eval

    feasible_matrix = data["matrix_task_uav_feasible"]
    pos_by_task = {g_idx: pos for pos, g_idx in enumerate(active_tasks)}

    A_new = A[:]
    changed = False

    for tid, tasks in helper.target_to_tasks_map.items():
        if T[tid - 1] != 1:
            continue
        pos_list = []
        for g_idx in tasks:
            pos = pos_by_task.get(g_idx)
            if pos is not None:
                pos_list.append(pos)
        if len(pos_list) < 2:
            continue

        u_prev = A_new[pos_list[0]]
        for pos in pos_list[1:]:
            u_cur = A_new[pos]
            if u_cur != u_prev:
                g_idx = active_tasks[pos]
                if feasible_matrix[g_idx][u_prev - 1] == 1:
                    A_new[pos] = u_prev
                    changed = True
            u_prev = A_new[pos]

    if not changed:
        return base_eval

    candidate = (T[:], A_new, P[:])
    if prescreen_stats is not None:
        prescreen_stats["attempts"] = prescreen_stats.get("attempts", 0) + 1

    # Strict pre-screening for the feasible-improvement mode.
    if (not accept_infeasible) and ta_ub_fn is not None:
        ub_val = ta_ub_fn(T, A_new)
        # Prune against local feasible primary objective only.
        if base_feasible_primary is not None and ub_val < base_feasible_primary:
            if prescreen_stats is not None:
                prescreen_stats["ub_prunes"] = prescreen_stats.get("ub_prunes", 0) + 1
            return base_eval
    if (not accept_infeasible) and lb_infeasible_fn is not None:
        if lb_infeasible_fn(T, A_new, active_tasks):
            if prescreen_stats is not None:
                prescreen_stats["lb_prunes"] = prescreen_stats.get("lb_prunes", 0) + 1
            return base_eval

    if prescreen_stats is not None:
        prescreen_stats["evals"] = prescreen_stats.get("evals", 0) + 1
    cand_eval = _run_evaluator(candidate, data, flight_time_matrix, H=H, evaluator=evaluator)

    if accept_infeasible:
        should_accept = dominates(cand_eval, base_eval)
    else:
        should_accept = cand_eval.feasible and dominates(cand_eval, base_eval)

    if should_accept:
        return cand_eval
    return base_eval
