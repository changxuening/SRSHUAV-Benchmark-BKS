from typing import List, Tuple, Dict, Any

try:
    from .p_projection import (
        build_p_projection,
        is_neutral_adjacent_swap as projection_is_neutral_adjacent_swap,
        is_neutral_two_swap as projection_is_neutral_two_swap,
    )
except Exception:  # pragma: no cover
    from p_projection import (  # type: ignore
        build_p_projection,
        is_neutral_adjacent_swap as projection_is_neutral_adjacent_swap,
        is_neutral_two_swap as projection_is_neutral_two_swap,
    )


Chromosome = Tuple[List[int], List[int], List[int]]


class Accelerator:
    @staticmethod
    def check_capability_lemma(
        chrom: Chromosome,
        data: Dict[str, Any],
        helper: Any,
    ) -> bool:
        """
        Quick capability check: every selected target (T=1) must have all its subtasks
        covered by at least one compatible UAV.
        """
        T, _, _ = chrom
        feasible_matrix = data["matrix_task_uav_feasible"]

        for idx, val in enumerate(T):
            if val == 1:
                tid = idx + 1  # 1-based
                tasks = helper.target_to_tasks_map[tid]
                for g_idx in tasks:
                    if sum(feasible_matrix[g_idx]) == 0:
                        return False
        return True

    @staticmethod
    def is_neutral_adjacent_swap(chrom: Chromosome, idx: int, helper: Any) -> bool:
        """
        Adjacent swap neutrality:
        Resolve UAVs by counting P occurrences; if UAVs differ, the move is neutral.
        """
        _, A, P = chrom
        if idx < 0 or idx >= len(P) - 1:
            return True  # out of range -> neutral/no-op
        if len(A) != len(P):
            return False  # conservative: possible impact
        projection = build_p_projection(chrom, helper)
        if projection is None:
            return False
        return projection_is_neutral_adjacent_swap(projection, P, idx)

    @staticmethod
    def is_neutral_two_swap(chrom: Chromosome, i: int, j: int, helper: Any) -> bool:
        """
        Two-point swap neutrality (i <-> j):
        - Same target id -> neutral.
        - Same UAV -> order on that UAV changes -> effective (not neutral).
        - Different UAVs:
            If there is any task of uav_i or uav_j between i and j, their internal order
            changes -> effective; otherwise neutral.
        """
        _, A, P = chrom
        n = len(P)
        if n < 2 or i == j or i < 0 or j < 0 or i >= n or j >= n:
            return True  # invalid or no-op -> neutral
        if len(A) != n:
            return False  # conservative
        projection = build_p_projection(chrom, helper)
        if projection is None:
            return False
        return projection_is_neutral_two_swap(projection, P, i, j)
