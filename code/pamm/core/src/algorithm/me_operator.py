import math
import random
from typing import List, Tuple, Dict, Any, Optional

import numpy as np

try:
    from .accelerator import Accelerator
except Exception:  # pragma: no cover
    from accelerator import Accelerator  # type: ignore

# 定义染色体类型别名
Chromosome = Tuple[List[int], List[int], List[int]]

class EvolutionOperators:
    def __init__(self, data: Dict[str, Any], helper: Any):
        """
        Args:
            data: 数据字典，包含 'matrix_task_uav_feasible' 等
            helper: EncodingHelper 实例，提供 target_to_tasks_map 等映射
        """
        self.data = data
        self.helper = helper
        self._tcwc_weight_cache: Optional[Dict[int, float]] = None
        self._rebuild_a_options: Dict[str, Any] = {
            "mode": "scored_sampling",
            "parent_weight": 1.0,
            "proc_weight": 1.0,
            "load_weight": 0.35,
            "route_weight": 0.80,
            "same_target_weight": 0.25,
            "top_m": 2,
            "softmax_tau": 0.30,
            "new_target_force_sampling": True,
            "parent_agree_bonus": 0.40,
            "parent_disagree_bonus": 0.20,
            "use_load_penalty": True,
            "use_tail_route_cost": True,
        }

    def set_rebuild_a_options(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Update fixed-T rebuild-A options from the global parameter dict."""
        cfg = dict(self._rebuild_a_options)
        src = params or {}
        mode = str(src.get("rebuild_a_mode", cfg["mode"])).strip().lower()
        if mode not in {"legacy", "scored_sampling"}:
            mode = cfg["mode"]
        cfg["mode"] = mode
        cfg["parent_weight"] = max(0.0, float(src.get("rebuild_a_parent_weight", cfg["parent_weight"])))
        cfg["proc_weight"] = max(0.0, float(src.get("rebuild_a_proc_weight", cfg["proc_weight"])))
        cfg["load_weight"] = max(0.0, float(src.get("rebuild_a_load_weight", cfg["load_weight"])))
        cfg["route_weight"] = max(0.0, float(src.get("rebuild_a_route_weight", cfg["route_weight"])))
        cfg["same_target_weight"] = max(
            0.0, float(src.get("rebuild_a_same_target_weight", cfg["same_target_weight"]))
        )
        cfg["top_m"] = max(1, int(src.get("rebuild_a_top_m", cfg["top_m"])))
        cfg["softmax_tau"] = max(1e-6, float(src.get("rebuild_a_softmax_tau", cfg["softmax_tau"])))
        cfg["new_target_force_sampling"] = bool(
            src.get("rebuild_a_new_target_force_sampling", cfg["new_target_force_sampling"])
        )
        cfg["parent_agree_bonus"] = max(
            0.0, float(src.get("rebuild_a_parent_agree_bonus", cfg["parent_agree_bonus"]))
        )
        cfg["parent_disagree_bonus"] = max(
            0.0, float(src.get("rebuild_a_parent_disagree_bonus", cfg["parent_disagree_bonus"]))
        )
        cfg["use_load_penalty"] = bool(src.get("rebuild_a_use_load_penalty", cfg["use_load_penalty"]))
        cfg["use_tail_route_cost"] = bool(src.get("rebuild_a_use_tail_route_cost", cfg["use_tail_route_cost"]))
        self._rebuild_a_options = cfg

    @staticmethod
    def _normalize_binary_T(T: List[int]) -> List[int]:
        return [1 if int(v) == 1 else 0 for v in T]

    @staticmethod
    def _sample_weighted_without_replacement(
        candidates: List[int],
        weights: List[float],
        k: int,
        rng: Any,
    ) -> List[int]:
        items = list(zip(candidates, weights))
        chosen: List[int] = []
        k = max(0, min(int(k), len(items)))
        for _ in range(k):
            if not items:
                break
            total = sum(max(0.0, float(w)) for _, w in items)
            if total <= 1e-12:
                pick_idx = rng.randrange(len(items))
            else:
                r = rng.random() * total
                acc = 0.0
                pick_idx = len(items) - 1
                for idx, (_, w) in enumerate(items):
                    acc += max(0.0, float(w))
                    if acc >= r:
                        pick_idx = idx
                        break
            chosen.append(int(items[pick_idx][0]))
            items.pop(pick_idx)
        return chosen

    def _target_min_processing_proxy(self) -> Dict[int, float]:
        proc_mat = self.data.get("matrix_proce_time")
        if proc_mat is None:
            return {}
        target_to_tasks = getattr(self.helper, "target_to_tasks_map", {}) or {}
        n_targets = len(self.data.get("target_rewards", []))
        num_uav = len(self.data.get("uav_costs", []))
        proxy: Dict[int, float] = {}
        for tid in range(1, n_targets + 1):
            g_tasks = target_to_tasks.get(tid, [])
            total = 0.0
            for g_idx in g_tasks:
                feasible_vals = []
                for u_idx in range(num_uav):
                    try:
                        val = float(proc_mat[g_idx, u_idx])
                    except Exception:
                        val = float(proc_mat[g_idx][u_idx])
                    if math.isfinite(val) and val >= 0.0:
                        feasible_vals.append(val)
                if feasible_vals:
                    total += min(feasible_vals)
            proxy[tid] = total
        return proxy

    def _target_simple_scores(self) -> Dict[int, float]:
        rewards = list(self.data.get("target_rewards", []))
        proc_proxy = self._target_min_processing_proxy()
        scores: Dict[int, float] = {}
        for tid, reward in enumerate(rewards, start=1):
            scores[tid] = float(reward) - float(proc_proxy.get(tid, 0.0))
        return scores

    def make_T_local_move(
        self,
        T: List[int],
        rng: Any = random,
        move_mix: Optional[Dict[str, float]] = None,
        candidate_pool_size: int = 5,
        score_noise: float = 0.10,
    ) -> Tuple[List[int], str]:
        """
        Small-neighborhood T move with add / drop / swap.
        Returns (T_new, move_type).
        """
        T_base = self._normalize_binary_T(T)
        move_weights = dict(move_mix or {"add": 0.35, "drop": 0.25, "swap": 0.40})
        add_w = max(0.0, float(move_weights.get("add", 0.0)))
        drop_w = max(0.0, float(move_weights.get("drop", 0.0)))
        swap_w = max(0.0, float(move_weights.get("swap", 0.0)))
        total = add_w + drop_w + swap_w
        if total <= 1e-12:
            add_w, drop_w, swap_w = 0.35, 0.25, 0.40
            total = 1.0
        r = rng.random() * total
        if r < add_w:
            move_type = "add"
        elif r < add_w + drop_w:
            move_type = "drop"
        else:
            move_type = "swap"

        selected = [idx for idx, v in enumerate(T_base) if v == 1]
        unselected = [idx for idx, v in enumerate(T_base) if v == 0]
        if move_type == "add" and not unselected:
            return T_base[:], "add"
        if move_type == "drop" and not selected:
            move_type = "add" if unselected else "drop"
        if move_type == "swap":
            if not selected and unselected:
                move_type = "add"
            elif not unselected and selected:
                move_type = "drop"
            elif not selected and not unselected:
                return T_base[:], "swap"

        scores = self._target_simple_scores()
        cps = max(1, int(candidate_pool_size))
        noise = max(0.0, float(score_noise))

        def add_target(T_new: List[int]) -> bool:
            zeros = [idx for idx, v in enumerate(T_new) if v == 0]
            if not zeros:
                return False
            tids = [idx + 1 for idx in zeros]
            weights = [max(1e-6, scores.get(tid, 0.0) + noise * rng.random() + 1.0) for tid in tids]
            pool = self._sample_weighted_without_replacement(zeros, weights, min(cps, len(zeros)), rng)
            if not pool:
                return False
            chosen_idx = rng.choice(pool)
            T_new[chosen_idx] = 1
            return True

        def drop_target(T_new: List[int]) -> bool:
            ones = [idx for idx, v in enumerate(T_new) if v == 1]
            if not ones:
                return False
            tids = [idx + 1 for idx in ones]
            max_score = max((scores.get(tid, 0.0) for tid in tids), default=0.0)
            weights = [
                max(1e-6, (max_score - scores.get(tid, 0.0)) + noise * rng.random() + 1.0)
                for tid in tids
            ]
            pool = self._sample_weighted_without_replacement(ones, weights, min(cps, len(ones)), rng)
            if not pool:
                return False
            chosen_idx = rng.choice(pool)
            T_new[chosen_idx] = 0
            return True

        T_new = T_base[:]
        if move_type == "add":
            add_target(T_new)
        elif move_type == "drop":
            drop_target(T_new)
        else:
            drop_target(T_new)
            add_target(T_new)
        return self._normalize_binary_T(T_new), move_type

    def make_T_ruin_recreate(
        self,
        T: List[int],
        rng: Any = random,
        min_remove: int = 1,
        max_remove: int = 3,
        candidate_pool_size: int = 5,
        score_noise: float = 0.10,
    ) -> List[int]:
        """
        Medium-scale ruin-and-recreate T move.
        Removes q selected targets and inserts q unselected targets with randomized scores.
        """
        T_base = self._normalize_binary_T(T)
        T_new = T_base[:]
        n = len(T_new)
        if n == 0:
            return T_new
        low = max(1, int(min_remove))
        high = max(low, int(max_remove))
        q = rng.randint(low, high)
        scores = self._target_simple_scores()
        cps = max(1, int(candidate_pool_size))
        noise = max(0.0, float(score_noise))

        selected = [idx for idx, v in enumerate(T_new) if v == 1]
        if selected:
            q_remove = min(q, len(selected))
            tids = [idx + 1 for idx in selected]
            max_score = max((scores.get(tid, 0.0) for tid in tids), default=0.0)
            drop_weights = [
                max(1e-6, (max_score - scores.get(tid, 0.0)) + noise * rng.random() + 1.0)
                for tid in tids
            ]
            remove_pool = self._sample_weighted_without_replacement(
                selected,
                drop_weights,
                min(max(q_remove, cps), len(selected)),
                rng,
            )
            for idx in remove_pool[:q_remove]:
                T_new[idx] = 0

        unselected = [idx for idx, v in enumerate(T_new) if v == 0]
        if unselected:
            q_add = min(q, len(unselected))
            tids = [idx + 1 for idx in unselected]
            add_weights = [max(1e-6, scores.get(tid, 0.0) + noise * rng.random() + 1.0) for tid in tids]
            add_pool = self._sample_weighted_without_replacement(
                unselected,
                add_weights,
                min(max(q_add, cps), len(unselected)),
                rng,
            )
            for idx in add_pool[:q_add]:
                T_new[idx] = 1

        return self._normalize_binary_T(T_new)

    def crossover_T(self, T1: List[int], T2: List[int]) -> List[int]:
        """T层均匀交叉，亲本T长度一致"""
        # 创建新列表，避免修改输入
        T_new = [t1 if random.random() < 0.5 else t2 for t1, t2 in zip(T1, T2)]
        return T_new

    def mutate_T(self, T: List[int], p_mut: float = 0.05) -> List[int]:
        """T层位翻转变异"""
        T_new = T[:] # 浅拷贝
        mutated = False
        for i in range(len(T_new)):
            if random.random() < p_mut:
                T_new[i] = 1 - T_new[i]
                mutated = True
        
        return T_new

    def _compute_tcwc_target_weights(
        self,
        alpha: float = 0.65,
        risk_beta: float = 0.0,
        eps: float = 1e-9,
    ) -> Dict[int, float]:
        """
        Compute target weights for TCWC.
        Wi = Ri / (alpha * base_roundtrip_time + (1-alpha) * avg_pair_time + eps)
        Optional risk penalty by relative time-window tightness:
            Wi <- Wi / (1 + risk_beta * risk_norm)
        """
        n_targets = len(self.data["target_rewards"])
        rewards = np.asarray(self.data["target_rewards"], dtype=float)
        tx = np.asarray(self.data.get("target_x", []), dtype=float)
        ty = np.asarray(self.data.get("target_y", []), dtype=float)
        if tx.size != n_targets or ty.size != n_targets:
            # Fallback: reward-only weights
            return {i + 1: float(rewards[i]) for i in range(n_targets)}

        base_x = float(self.data.get("base_x", 0.0))
        base_y = float(self.data.get("base_y", 0.0))
        speeds = np.asarray(self.data.get("uav_speeds", []), dtype=float)
        valid_speeds = speeds[speeds > 1e-9]
        avg_speed = float(valid_speeds.mean()) if valid_speeds.size > 0 else 1.0

        alpha = max(0.0, min(1.0, float(alpha)))
        coords = np.column_stack((tx, ty))
        base_dist = np.sqrt((tx - base_x) ** 2 + (ty - base_y) ** 2)
        base_roundtrip_time = 2.0 * base_dist / avg_speed

        if n_targets > 1:
            diff = coords[:, None, :] - coords[None, :, :]
            pair_dist = np.sqrt((diff ** 2).sum(axis=2))
            avg_pair_dist = pair_dist.sum(axis=1) / max(1, (n_targets - 1))
            avg_pair_time = avg_pair_dist / avg_speed
        else:
            avg_pair_time = base_dist / avg_speed

        composite_cost = alpha * base_roundtrip_time + (1.0 - alpha) * avg_pair_time
        composite_cost = np.maximum(composite_cost, eps)
        w = rewards / composite_cost

        if risk_beta > 1e-12:
            rel_tw = self.data.get("relative_time_windows", {})
            risk_raw = np.zeros(n_targets, dtype=float)
            for tid in range(1, n_targets + 1):
                tasks = self.helper.target_to_tasks_map.get(tid, [])
                deltas = []
                for i in range(len(tasks) - 1):
                    key = (tasks[i] + 1, tasks[i + 1] + 1)
                    if key in rel_tw:
                        deltas.append(float(rel_tw[key]))
                if deltas:
                    tw_avg = max(eps, float(np.mean(deltas)))
                    risk_raw[tid - 1] = 1.0 / tw_avg
            max_risk = float(risk_raw.max()) if risk_raw.size > 0 else 0.0
            if max_risk > eps:
                risk_norm = risk_raw / max_risk
                w = w / (1.0 + float(risk_beta) * risk_norm)

        return {i + 1: float(max(eps, w[i])) for i in range(n_targets)}

    def _tcwc_pick_seed(
        self,
        T1: List[int],
        T2: List[int],
        p_seed_from_p1: float = 0.45,
        p_seed_from_p2: float = 0.35,
    ) -> int:
        """
        Bias-reduced seed selection:
        pick from active(P1), active(P2), or all targets.
        """
        n_targets = len(T1)
        all_tids = list(range(1, n_targets + 1))
        active1 = [i + 1 for i, v in enumerate(T1) if v == 1]
        active2 = [i + 1 for i, v in enumerate(T2) if v == 1]

        p1 = max(0.0, min(1.0, float(p_seed_from_p1)))
        p2 = max(0.0, min(1.0, float(p_seed_from_p2)))
        if p1 + p2 > 1.0:
            s = p1 + p2
            p1, p2 = p1 / s, p2 / s

        r = random.random()
        if r < p1 and active1:
            return random.choice(active1)
        if r < p1 + p2 and active2:
            return random.choice(active2)
        return random.choice(all_tids)

    def _tcwc_build_cluster(
        self,
        seed_tid: int,
        k: int,
    ) -> List[int]:
        """
        Build a spatial cluster around seed by nearest-target distance.
        """
        tx = np.asarray(self.data.get("target_x", []), dtype=float)
        ty = np.asarray(self.data.get("target_y", []), dtype=float)
        n_targets = len(tx)
        if n_targets == 0:
            return []
        k = max(1, min(int(k), n_targets))
        seed_idx = max(0, min(seed_tid - 1, n_targets - 1))
        seed_x, seed_y = float(tx[seed_idx]), float(ty[seed_idx])

        dist_items = []
        for idx in range(n_targets):
            d = math.hypot(float(tx[idx]) - seed_x, float(ty[idx]) - seed_y)
            dist_items.append((d, idx + 1))  # 1-based tid
        dist_items.sort(key=lambda x: x[0])
        return [tid for _, tid in dist_items[:k]]

    def crossover_T_tcwc(
        self,
        p1: Chromosome,
        p2: Chromosome,
        *,
        cluster_ratio_min: float = 0.2,
        cluster_ratio_max: float = 0.3,
        weight_alpha: float = 0.65,
        risk_beta: float = 0.0,
        p_seed_from_p1: float = 0.45,
        p_seed_from_p2: float = 0.35,
        score_temp: float = 1.0,
        min_parent_prob: float = 0.1,
        p_mut: float = 0.05,
        use_weight_cache: bool = True,
    ) -> Tuple[List[int], Dict[str, Any]]:
        """
        Target Clustering Weighted Crossover (TCWC): generate T with
        spatial block inheritance + weighted adaptive exchange.
        Returns (T_new, meta).
        """
        T1, _, _ = p1
        T2, _, _ = p2
        n_targets = len(T1)
        if n_targets == 0:
            return [], {"cluster_size": 0, "seed_tid": None, "score1": 0.0, "score2": 0.0, "chosen_parent": 1}

        if use_weight_cache and self._tcwc_weight_cache is not None:
            W = self._tcwc_weight_cache
        else:
            W = self._compute_tcwc_target_weights(alpha=weight_alpha, risk_beta=risk_beta)
            if use_weight_cache:
                self._tcwc_weight_cache = W

        rmin = max(0.0, min(1.0, float(cluster_ratio_min)))
        rmax = max(rmin, min(1.0, float(cluster_ratio_max)))
        k_min = max(1, int(round(n_targets * rmin)))
        k_max = max(k_min, int(round(n_targets * rmax)))
        k = random.randint(k_min, k_max)

        seed_tid = self._tcwc_pick_seed(
            T1,
            T2,
            p_seed_from_p1=p_seed_from_p1,
            p_seed_from_p2=p_seed_from_p2,
        )
        cluster = self._tcwc_build_cluster(seed_tid, k)
        cluster_set = set(cluster)

        score1 = float(sum((T1[tid - 1] * W.get(tid, 0.0)) for tid in cluster))
        score2 = float(sum((T2[tid - 1] * W.get(tid, 0.0)) for tid in cluster))
        temp = max(1e-6, float(score_temp))
        diff = (score1 - score2) / temp
        diff = max(-60.0, min(60.0, diff))
        p_choose1 = 1.0 / (1.0 + math.exp(-diff))
        min_prob = max(0.0, min(0.49, float(min_parent_prob)))
        p_choose1 = max(min_prob, min(1.0 - min_prob, p_choose1))
        chosen_parent = 1 if random.random() < p_choose1 else 2

        T_new = [0] * n_targets
        for tid in range(1, n_targets + 1):
            idx = tid - 1
            if tid in cluster_set:
                T_new[idx] = T1[idx] if chosen_parent == 1 else T2[idx]
            else:
                T_new[idx] = T1[idx] if random.random() < 0.5 else T2[idx]

        T_new = self.mutate_T(T_new, p_mut=p_mut)
        meta = {
            "cluster_size": len(cluster),
            "seed_tid": seed_tid,
            "score1": score1,
            "score2": score2,
            "chosen_parent": chosen_parent,
            "p_choose1": p_choose1,
        }
        return T_new, meta

    # --------- A/P 修复与变异（用于同 T 桶内“无性”变异） ---------
    def _needed_counts_from_T(self, T: List[int]) -> Dict[int, int]:
        """目标编号所需的出现次数dict"""
        needed = {}
        for idx, val in enumerate(T):
            if val == 1:
                tid = idx + 1
                needed[tid] = len(self.helper.target_to_tasks_map.get(tid, []))
        return needed

    def _repair_A_for_T(self, T: List[int], A_old: List[int]) -> Tuple[List[int], List[int]]:
        """
        让 A 与 T 的激活任务长度匹配；在可行时复用旧分配。
        返回 (A_new, active_tasks)。
        """
        active_tasks = self.helper.build_active_tasks(T)
        feasible_matrix = self.data['matrix_task_uav_feasible']
        num_uavs = len(self.data['uav_costs'])

        assignment_map = {}
        if len(A_old) == len(active_tasks):
            assignment_map = {g_idx: uav for g_idx, uav in zip(active_tasks, A_old)}

        A_new = []
        for g_idx in active_tasks:
            if g_idx in assignment_map:
                A_new.append(assignment_map[g_idx])
            else:
                compat = [k + 1 for k in range(num_uavs) if feasible_matrix[g_idx][k] == 1]
                if not compat:
                    A_new.append(random.randint(1, num_uavs))
                else:
                    A_new.append(random.choice(compat))
        return A_new, active_tasks

    def mutate_A_for_T(self, chrom: Chromosome, p_mut: float = 0.3) -> List[int]:
        """""
        固定 T，先修复长度，再对 A 依概率（若可选其他兼容 UAV）。
        """""
        T, A_old, _ = chrom
        active_tasks = self.helper.build_active_tasks(T)
        if len(A_old) == len(active_tasks):
            A_new = A_old[:]
        else:
            A_new, active_tasks = self._repair_A_for_T(T, A_old)

        if not active_tasks:
            return A_new

        feasible_matrix = self.data['matrix_task_uav_feasible']
        num_uavs = len(self.data['uav_costs'])

        for idx, g_idx in enumerate(active_tasks):
            if random.random() < p_mut:
                compat = [k + 1 for k in range(num_uavs) if feasible_matrix[g_idx][k] == 1]
                alternatives = [c for c in compat if c != A_new[idx]]
                if alternatives:
                    A_new[idx] = random.choice(alternatives)
        return A_new


    def mutate_A_structured(
        self,
        chrom: Chromosome,
        p_mut: float = 0.1,
        p_target: float = 0.6,
        p_swap: float = 0.3,
    ) -> List[int]:
        """
        Structured A mutation under fixed T:
        - target-level consolidation (assign a target to one UAV when feasible)
        - used-UAV bundle swap
        - fallback to random mutation
        """
        T, A_old, _ = chrom
        active_tasks = self.helper.build_active_tasks(T)
        if len(A_old) == len(active_tasks):
            A_base = A_old[:]
        else:
            A_base, active_tasks = self._repair_A_for_T(T, A_old)

        if not active_tasks:
            return A_base

        feasible_matrix = self.data['matrix_task_uav_feasible']
        num_uavs = len(self.data['uav_costs'])
        proc_mat = self.data.get('matrix_proce_time')
        pos_by_task = {g_idx: pos for pos, g_idx in enumerate(active_tasks)}

        def target_consolidation():
            candidates = []
            for tid, tasks in self.helper.target_to_tasks_map.items():
                if T[tid - 1] != 1:
                    continue
                tasks_active = [g for g in tasks if g in pos_by_task]
                if not tasks_active:
                    continue
                positions = [pos_by_task[g] for g in tasks_active]
                assigned = {A_base[pos] for pos in positions}
                if len(assigned) > 1:
                    candidates.append((positions, tasks_active))
            if not candidates:
                return None
            positions, tasks_active = random.choice(candidates)

            best_uav = None
            best_score = float('inf')
            for uav_idx in range(num_uavs):
                if any(feasible_matrix[g_idx][uav_idx] != 1 for g_idx in tasks_active):
                    continue
                if proc_mat is None:
                    score = 0.0
                else:
                    score = sum(float(proc_mat[g_idx, uav_idx]) for g_idx in tasks_active)
                if score < best_score:
                    best_score = score
                    best_uav = uav_idx + 1

            if best_uav is None:
                return None
            A_new = A_base[:]
            for pos in positions:
                A_new[pos] = best_uav
            if A_new == A_base:
                return None
            return A_new

        def bundle_swap():
            used_uavs = sorted(set(A_base))
            if len(used_uavs) < 2:
                return None
            u1, u2 = random.sample(used_uavs, 2)
            A_new = A_base[:]
            changed = False
            for pos, g_idx in enumerate(active_tasks):
                if A_base[pos] == u1 and feasible_matrix[g_idx][u2 - 1] == 1:
                    A_new[pos] = u2
                    changed = True
                elif A_base[pos] == u2 and feasible_matrix[g_idx][u1 - 1] == 1:
                    A_new[pos] = u1
                    changed = True
            if not changed:
                return None
            return A_new

        r = random.random()
        if r < p_target:
            candidate = target_consolidation()
            if candidate is not None:
                return candidate
        if r < p_target + p_swap:
            candidate = bundle_swap()
            if candidate is not None:
                return candidate
        return self.mutate_A_for_T((T, A_base, []), p_mut=p_mut)


    def _repair_P_for_T(self, T: List[int], P_old: List[int]) -> List[int]:
        """
        调整 P 使其目标出现次数与 T 激活的子任务数一致。
        """
        needed_counts = self._needed_counts_from_T(T)
        current_counts: Dict[int, int] = {}
        P_remained: List[int] = []

        for tid in P_old:
            if tid in needed_counts:
                cnt = current_counts.get(tid, 0)
                if cnt < needed_counts[tid]:
                    P_remained.append(tid)
                    current_counts[tid] = cnt + 1

        P_new = P_remained
        missing_ids: List[int] = []
        for tid, total_needed in needed_counts.items():
            have = current_counts.get(tid, 0)
            if have < total_needed:
                missing_ids.extend([tid] * (total_needed - have))

        for tid in missing_ids:
            insert_pos = random.randint(0, len(P_new))
            P_new.insert(insert_pos, tid)

        return P_new

    def mutate_P_for_T(self, chrom: Chromosome) -> List[int]:
        """
        固定 T，修复 P 的计数后做一次随机交换（若长度>1）。
        """
        T, _, P_old = chrom
        P_new = self._repair_P_for_T(T, P_old)
        if len(P_new) > 1:
            i, j = random.sample(range(len(P_new)), 2)
            P_new[i], P_new[j] = P_new[j], P_new[i]
        return P_new

    def asexual_clone(self, chrom: Chromosome) -> Chromosome:
        """
        同 T 桶仅有一个个体时的“无性繁殖”：保持 T，变异 A 与 P
        """
        T, _, P_old = chrom
        A_new = self.mutate_A_structured(chrom)
        P_new = self.mutate_P_for_T((T, A_new, P_old))
        return (T[:], A_new, P_new)

    #     def generate_T_explore(self, p1: Chromosome, p2: Chromosome) -> Chromosome:
    #         """
    #         T层探索型算子：改变T，并修复A和P
    #         逻辑：减少的任务从P中删除，增加的子任务随机插入P。
    #         """
    #         T1, A1, P1 = p1
    #         T2, _, _ = p2
    #
    #         # 1. 产生新 T (交叉 + 变异)
    #         T_new = self.crossover_T(T1, T2)
    #         T_new = self.mutate_T(T_new)
    #
    #         # 2. 获取旧的和新的激活子任务列表 (子任务全局索引)
    #         active_old = self.helper.build_active_tasks(T1)
    #         active_new = self.helper.build_active_tasks(T_new)
    #
    #         # 建立旧 A 的映射 {global_task_idx: uav_id}
    #         # 注意：A1 的长度必须和 active_old 一致，这里做一个安全检查
    #         if len(A1) != len(active_old):
    #             # 如果父代本身长度不对，这通常是严重的逻辑错误，这里做个简单回退或报错
    #             # 为保证鲁棒性，这里重新生成 A
    #             old_assignment = {}
    #         else:
    #             old_assignment = {g_idx: uav for g_idx, uav in zip(active_old, A1)}
    #
    #         # 3. 修复 A：继承旧值，新任务随机分配兼容无人机
    #         A_new = []
    #         feasible_matrix = self.data['matrix_task_uav_feasible']
    #         num_uavs = len(self.data['uav_costs'])
    #
    #         for g_idx in active_new:
    #             if g_idx in old_assignment:
    #                 A_new.append(old_assignment[g_idx])
    #             else:
    #                 # 找出兼容该任务的无人机列表 (索引 + 1)
    #                 # matrix 行是任务，列是 UAV
    #                 compat = [k + 1 for k in range(num_uavs) if feasible_matrix[g_idx][k] == 1]
    #                 if not compat:
    #                     # 极罕见情况：任务无兼容无人机（通常数据加载时会检查），随机分一个防止报错
    #                     A_new.append(random.randint(1, num_uavs))
    #                 else:
    #                     A_new.append(random.choice(compat))
    #
    #         # 4. 修复 P
    #         # 计算 T_new 下每个目标需要的出现次数
    #         # helper.target_to_tasks_map key是 1-based target ID
    #         needed_counts = self._needed_counts_from_T(T_new)
    #
    #         # 4.1 删除：从旧 P 中保留依然需要的 ID
    #         P_remained = []
    #         current_counts = {} # 记录 P_remained 中已有的次数
    #
    #         for tid in P1:
    #             if tid in needed_counts:
    #                 cnt = current_counts.get(tid, 0)
    #                 if cnt < needed_counts[tid]:
    #                     P_remained.append(tid)
    #                     current_counts[tid] = cnt + 1
    #
    #         # 4.2 插入：补全缺少的次数
    #         P_new = P_remained
    #
    #         # 找出还需要补哪些 ID
    #         missing_ids = []
    #         for tid, total_needed in needed_counts.items():
    #             have = current_counts.get(tid, 0)
    #             if have < total_needed:
    #                 missing_ids.extend([tid] * (total_needed - have))
    #
    #         # 均匀随机插入
    #         for tid in missing_ids:
    #             # 在 [0, len(P_new)] 范围内随机选位置插入
    #             insert_pos = random.randint(0, len(P_new))
    #             P_new.insert(insert_pos, tid)
    #
    #         return (T_new, A_new, P_new)
    #
    
    # Legacy rebuild_AP_for_T implementation kept for manual rollback.
    #
    # def rebuild_AP_for_T(
    #     self,
    #     T_new: List[int],
    #     p1: Chromosome,
    #     p2: Chromosome,
    # ) -> Chromosome:
    #     """
    #     Rebuild A/P for a given T.
    #     A strategy:
    #     - merge parent assignments for the same task when available
    #     - use efficiency heuristic for newly activated tasks
    #     """
    #     T1, A1, P1 = p1
    #     T2, A2, _ = p2
    #
    #     active_new = []
    #     active_target_ids = []
    #     for tid, tasks in self.helper.target_to_tasks_map.items():
    #         if T_new[tid - 1] == 1:
    #             for g_idx in tasks:
    #                 active_new.append(g_idx)
    #                 active_target_ids.append(tid)
    #
    #     active_p1 = self.helper.build_active_tasks(T1)
    #     active_p2 = self.helper.build_active_tasks(T2)
    #
    #     if len(A1) == len(active_p1):
    #         assign_p1 = {g_idx: uav for g_idx, uav in zip(active_p1, A1)}
    #     else:
    #         assign_p1 = {}
    #
    #     if len(A2) == len(active_p2):
    #         assign_p2 = {g_idx: uav for g_idx, uav in zip(active_p2, A2)}
    #     else:
    #         assign_p2 = {}
    #
    #     feasible_matrix = self.data['matrix_task_uav_feasible']
    #     proc_mat = self.data.get('matrix_proce_time')
    #     num_uavs = len(self.data['uav_costs'])
    #
    #     def is_compatible(task_idx: int, uav_id: int) -> bool:
    #         uav_idx = uav_id - 1
    #         if uav_idx < 0 or uav_idx >= num_uavs:
    #             return False
    #         return feasible_matrix[task_idx][uav_idx] == 1
    #
    #     def pick_parent_uav(task_idx: int, uav1: int, uav2: int) -> int:
    #         if uav1 is None:
    #             return uav2
    #         if uav2 is None:
    #             return uav1
    #         if proc_mat is None:
    #             return uav1
    #         p1 = proc_mat[task_idx][uav1 - 1]
    #         p2 = proc_mat[task_idx][uav2 - 1]
    #         if p1 <= p2 + 1e-9:
    #             return uav1
    #         return uav2
    #
    #     def efficiency_assign(task_idx: int, tid: int, last_uav_for_target: Dict[int, int]) -> int:
    #         compat = [k for k in range(num_uavs) if feasible_matrix[task_idx][k] == 1]
    #         if not compat:
    #             return random.randint(1, num_uavs)
    #
    #         keep = last_uav_for_target.get(tid)
    #         if keep is not None and (keep - 1) in compat:
    #             if proc_mat is None:
    #                 return keep
    #             best_uav = keep - 1
    #             best_time = proc_mat[task_idx][best_uav]
    #         else:
    #             best_uav = None
    #             best_time = float("inf")
    #
    #         if proc_mat is None:
    #             return random.choice(compat) + 1
    #
    #         for k in compat:
    #             p = proc_mat[task_idx][k]
    #             if p < best_time - 1e-9:
    #                 best_time = p
    #                 best_uav = k
    #
    #         if best_uav is None:
    #             best_uav = random.choice(compat)
    #         return best_uav + 1
    #
    #     A_new = []
    #     last_uav_for_target: Dict[int, int] = {}
    #     for task_idx, tid in zip(active_new, active_target_ids):
    #         uav1 = assign_p1.get(task_idx)
    #         if uav1 is not None and not is_compatible(task_idx, uav1):
    #             uav1 = None
    #         uav2 = assign_p2.get(task_idx)
    #         if uav2 is not None and not is_compatible(task_idx, uav2):
    #             uav2 = None
    #
    #         chosen = pick_parent_uav(task_idx, uav1, uav2)
    #         if chosen is None:
    #             chosen = efficiency_assign(task_idx, tid, last_uav_for_target)
    #
    #         A_new.append(chosen)
    #         last_uav_for_target[tid] = chosen
    #
    #     needed_counts = self._needed_counts_from_T(T_new)
    #     P_remained = []
    #     current_counts = {}
    #
    #     for tid in P1:
    #         if tid in needed_counts:
    #             cnt = current_counts.get(tid, 0)
    #             if cnt < needed_counts[tid]:
    #                 P_remained.append(tid)
    #                 current_counts[tid] = cnt + 1
    #
    #     P_new = P_remained
    #     missing_ids = []
    #     for tid, total_needed in needed_counts.items():
    #         have = current_counts.get(tid, 0)
    #         if have < total_needed:
    #             missing_ids.extend([tid] * (total_needed - have))
    #
    #     for tid in missing_ids:
    #         insert_pos = random.randint(0, len(P_new))
    #         P_new.insert(insert_pos, tid)
    #
    #     return (T_new, A_new, P_new)

    def _rebuild_parent_support(
        self,
        task_idx: int,
        uav_id: int,
        parent_uav1: Optional[int],
        parent_uav2: Optional[int],
    ) -> float:
        cfg = self._rebuild_a_options
        parent_support = 0.0
        if parent_uav1 == uav_id and parent_uav2 == uav_id:
            parent_support = cfg["parent_weight"] + cfg["parent_agree_bonus"]
        elif parent_uav1 == uav_id or parent_uav2 == uav_id:
            parent_support = cfg["parent_weight"] + cfg["parent_disagree_bonus"]
        return float(parent_support)

    def _rebuild_proc_penalty(self, task_idx: int, compat_uavs: List[int], uav_id: int) -> float:
        proc_mat = self.data.get("matrix_proce_time")
        if proc_mat is None or len(compat_uavs) <= 1:
            return 0.0
        proc_values = [float(proc_mat[task_idx][cand - 1]) for cand in compat_uavs]
        low = min(proc_values)
        high = max(proc_values)
        if high <= low + 1e-9:
            return 0.0
        current = float(proc_mat[task_idx][uav_id - 1])
        normalized = (current - low) / (high - low)
        return float(self._rebuild_a_options["proc_weight"]) * normalized

    def _rebuild_load_penalty(
        self,
        compat_uavs: List[int],
        uav_id: int,
        uav_loads: Dict[int, float],
    ) -> float:
        cfg = self._rebuild_a_options
        if (not cfg["use_load_penalty"]) or len(compat_uavs) <= 1:
            return 0.0
        loads = [float(uav_loads.get(cand, 0.0)) for cand in compat_uavs]
        low = min(loads)
        high = max(loads)
        if high <= low + 1e-9:
            return 0.0
        current = float(uav_loads.get(uav_id, 0.0))
        normalized = (current - low) / (high - low)
        return float(cfg["load_weight"]) * normalized

    def _rebuild_same_target_bonus(
        self,
        tid: int,
        uav_id: int,
        last_uav_for_target: Dict[int, int],
    ) -> float:
        if last_uav_for_target.get(tid) == uav_id:
            return float(self._rebuild_a_options["same_target_weight"])
        return 0.0

    def _rebuild_route_penalty(
        self,
        task_idx: int,
        compat_uavs: List[int],
        uav_id: int,
        tail_node_by_uav: Dict[int, int],
    ) -> float:
        cfg = self._rebuild_a_options
        if (not cfg["use_tail_route_cost"]) or len(compat_uavs) <= 1:
            return 0.0
        flight_time_matrix = getattr(self.helper, "flight_time_matrix", None)
        proc_mat = self.data.get("matrix_proce_time")
        if flight_time_matrix is None:
            return 0.0

        task_node = int(task_idx) + 1

        def _tail_delta(candidate_uav: int) -> float:
            try:
                uav_idx = int(candidate_uav) - 1
                tail_node = int(tail_node_by_uav.get(int(candidate_uav), 0))
                travel_to = float(flight_time_matrix[uav_idx, tail_node, task_node])
                travel_back = float(flight_time_matrix[uav_idx, task_node, 0])
                travel_old = float(flight_time_matrix[uav_idx, tail_node, 0])
                proc = 0.0
                if proc_mat is not None:
                    proc = float(proc_mat[task_idx][uav_idx])
                delta = travel_to + proc + travel_back - travel_old
                if not math.isfinite(delta):
                    return 0.0
                return max(0.0, delta)
            except Exception:
                return 0.0

        deltas = [_tail_delta(cand) for cand in compat_uavs]
        low = min(deltas)
        high = max(deltas)
        if high <= low + 1e-9:
            return 0.0
        current = _tail_delta(uav_id)
        normalized = (current - low) / (high - low)
        return float(cfg["route_weight"]) * normalized

    def _sample_rebuild_candidate(self, scored_candidates: List[Tuple[int, float]]) -> int:
        if len(scored_candidates) == 1:
            return int(scored_candidates[0][0])
        top_m = max(1, int(self._rebuild_a_options["top_m"]))
        tau = max(1e-6, float(self._rebuild_a_options["softmax_tau"]))
        ranked = sorted(scored_candidates, key=lambda item: item[1], reverse=True)[:top_m]
        max_score = max(score for _, score in ranked)
        weights = [math.exp((score - max_score) / tau) for _, score in ranked]
        return int(random.choices([uav_id for uav_id, _ in ranked], weights=weights, k=1)[0])

    def rebuild_AP_for_T(
        self,
        T_new: List[int],
        p1: Chromosome,
        p2: Chromosome,
    ) -> Chromosome:
        """
        Rebuild A/P for a fixed T using a lightweight scored-sampling assignment rule.

        The new rule still prefers parent-supported and efficient assignments, but it
        no longer deterministically locks onto one UAV. It scores each compatible UAV
        by parent support, processing efficiency, current rebuild load, and same-target
        continuity, then samples from the top-ranked candidates.
        """
        T1, A1, P1 = p1
        T2, A2, _ = p2

        active_new: List[int] = []
        active_target_ids: List[int] = []
        for tid, tasks in self.helper.target_to_tasks_map.items():
            if T_new[tid - 1] == 1:
                for g_idx in tasks:
                    active_new.append(g_idx)
                    active_target_ids.append(tid)

        active_p1 = self.helper.build_active_tasks(T1)
        active_p2 = self.helper.build_active_tasks(T2)

        assign_p1 = {g_idx: uav for g_idx, uav in zip(active_p1, A1)} if len(A1) == len(active_p1) else {}
        assign_p2 = {g_idx: uav for g_idx, uav in zip(active_p2, A2)} if len(A2) == len(active_p2) else {}

        feasible_matrix = self.data["matrix_task_uav_feasible"]
        proc_mat = self.data.get("matrix_proce_time")
        num_uavs = len(self.data["uav_costs"])
        cfg = self._rebuild_a_options

        def compat_uavs(task_idx: int) -> List[int]:
            return [u_idx + 1 for u_idx in range(num_uavs) if feasible_matrix[task_idx][u_idx] == 1]

        def is_compatible(task_idx: int, uav_id: Optional[int]) -> bool:
            if uav_id is None:
                return False
            uav_idx = uav_id - 1
            return 0 <= uav_idx < num_uavs and feasible_matrix[task_idx][uav_idx] == 1

        def legacy_choose(task_idx: int, tid: int, parent_uav1: Optional[int], parent_uav2: Optional[int]) -> int:
            if parent_uav1 is None:
                chosen = parent_uav2
            elif parent_uav2 is None:
                chosen = parent_uav1
            elif proc_mat is None:
                chosen = parent_uav1
            else:
                p1_time = proc_mat[task_idx][parent_uav1 - 1]
                p2_time = proc_mat[task_idx][parent_uav2 - 1]
                chosen = parent_uav1 if p1_time <= p2_time + 1e-9 else parent_uav2

            if chosen is not None:
                return int(chosen)

            compat = compat_uavs(task_idx)
            if not compat:
                return random.randint(1, num_uavs)

            keep = last_uav_for_target.get(tid)
            if keep is not None and keep in compat:
                best_uav = keep
                best_time = float(proc_mat[task_idx][keep - 1]) if proc_mat is not None else 0.0
            else:
                best_uav = None
                best_time = float("inf")

            if proc_mat is None:
                return int(random.choice(compat))
            for uav_id in compat:
                p_val = float(proc_mat[task_idx][uav_id - 1])
                if p_val < best_time - 1e-9:
                    best_time = p_val
                    best_uav = uav_id
            return int(best_uav if best_uav is not None else random.choice(compat))

        A_new: List[int] = []
        last_uav_for_target: Dict[int, int] = {}
        uav_loads: Dict[int, float] = {uav_id: 0.0 for uav_id in range(1, num_uavs + 1)}
        tail_node_by_uav: Dict[int, int] = {uav_id: 0 for uav_id in range(1, num_uavs + 1)}
        seen_target_ids = set()
        for task_idx, tid in zip(active_new, active_target_ids):
            parent_uav1 = assign_p1.get(task_idx)
            if not is_compatible(task_idx, parent_uav1):
                parent_uav1 = None
            parent_uav2 = assign_p2.get(task_idx)
            if not is_compatible(task_idx, parent_uav2):
                parent_uav2 = None

            if str(cfg["mode"]).lower() == "legacy":
                chosen = legacy_choose(task_idx, tid, parent_uav1, parent_uav2)
            else:
                compat = compat_uavs(task_idx)
                if not compat:
                    chosen = random.randint(1, num_uavs)
                else:
                    is_new_target_head = (
                        tid not in seen_target_ids and parent_uav1 is None and parent_uav2 is None
                    )
                    scored_candidates: List[Tuple[int, float]] = []
                    for uav_id in compat:
                        score = 0.0
                        score += self._rebuild_parent_support(task_idx, uav_id, parent_uav1, parent_uav2)
                        score -= self._rebuild_proc_penalty(task_idx, compat, uav_id)
                        score -= self._rebuild_load_penalty(compat, uav_id, uav_loads)
                        score -= self._rebuild_route_penalty(task_idx, compat, uav_id, tail_node_by_uav)
                        score += self._rebuild_same_target_bonus(tid, uav_id, last_uav_for_target)
                        scored_candidates.append((int(uav_id), float(score)))

                    if (
                        is_new_target_head
                        and bool(cfg["new_target_force_sampling"])
                        and len(scored_candidates) > 1
                    ):
                        chosen = self._sample_rebuild_candidate(scored_candidates)
                    else:
                        chosen = self._sample_rebuild_candidate(scored_candidates)

            A_new.append(int(chosen))
            last_uav_for_target[tid] = int(chosen)
            seen_target_ids.add(tid)
            if proc_mat is not None and 1 <= int(chosen) <= num_uavs:
                uav_loads[int(chosen)] += float(proc_mat[task_idx][int(chosen) - 1])
            tail_node_by_uav[int(chosen)] = int(task_idx) + 1

        needed_counts = self._needed_counts_from_T(T_new)
        P_remained: List[int] = []
        current_counts: Dict[int, int] = {}
        for tid in P1:
            if tid in needed_counts:
                cnt = current_counts.get(tid, 0)
                if cnt < needed_counts[tid]:
                    P_remained.append(tid)
                    current_counts[tid] = cnt + 1

        P_new = P_remained
        missing_ids: List[int] = []
        for tid, total_needed in needed_counts.items():
            have = current_counts.get(tid, 0)
            if have < total_needed:
                missing_ids.extend([tid] * (total_needed - have))

        for tid in missing_ids:
            insert_pos = random.randint(0, len(P_new))
            P_new.insert(insert_pos, tid)

        return (T_new, A_new, P_new)

    def generate_AP_refine(
        self,
        p1: Chromosome,
        p2: Chromosome,
        *,
        a_block_random_ratio: float = 0.2,
        a_block_handoff_lambda: float = 0.3,
        a_block_infeasible_penalty: float = 1000000.0,
        a_block_tau: float = 8.0,
        a_block_eta_keep: float = 0.6,
        a_block_zeta_parent: float = 0.3,
        a_block_uniform_prob: float = 0.05,
        a_block_tie_random_prob: float = 0.3,
        a_point_mut_prob: float = 0.05,
        p_mut_prob: float = 0.2,
    ) -> Chromosome:
        """
        AP refine operator under fixed T:
        - A crossover: target-block inheritance with optional guided random reconstruction.
        - P mutation: apply one simple random swap with a small probability.
        """
        T, A1_raw, P1 = p1
        _, A2_raw, P2 = p2

        a_block_random_ratio = max(0.0, min(1.0, float(a_block_random_ratio)))
        a_block_handoff_lambda = max(0.0, float(a_block_handoff_lambda))
        a_block_infeasible_penalty = max(0.0, float(a_block_infeasible_penalty))
        a_block_tau = max(1e-6, float(a_block_tau))
        a_block_uniform_prob = max(0.0, min(1.0, float(a_block_uniform_prob)))
        a_block_tie_random_prob = max(0.0, min(1.0, float(a_block_tie_random_prob)))
        a_point_mut_prob = max(0.0, min(1.0, float(a_point_mut_prob)))
        p_mut_prob = max(0.0, min(1.0, float(p_mut_prob)))

        active_tasks = self.helper.build_active_tasks(T)
        if len(A1_raw) == len(active_tasks):
            A1 = A1_raw[:]
        else:
            A1, _ = self._repair_A_for_T(T, A1_raw)
        if len(A2_raw) == len(active_tasks):
            A2 = A2_raw[:]
        else:
            A2, _ = self._repair_A_for_T(T, A2_raw)

        feasible_matrix = self.data["matrix_task_uav_feasible"]
        proc_mat = self.data.get("matrix_proce_time")
        num_uavs = len(self.data["uav_costs"])

        def compat_uavs(task_idx: int) -> List[int]:
            return [k + 1 for k in range(num_uavs) if feasible_matrix[task_idx][k] == 1]

        def pick_best_compatible(task_idx: int, preferred: Optional[int] = None) -> int:
            compat = compat_uavs(task_idx)
            if not compat:
                return random.randint(1, num_uavs)
            if preferred is not None and preferred in compat:
                return preferred
            if proc_mat is None:
                return random.choice(compat)
            return min(compat, key=lambda u: float(proc_mat[task_idx][u - 1]))

        def block_score(A_parent: List[int], pos_list: List[int]) -> float:
            score = 0.0
            prev_uav = None
            for pos in pos_list:
                g_idx = active_tasks[pos]
                uav_id = A_parent[pos]
                if uav_id < 1 or uav_id > num_uavs or feasible_matrix[g_idx][uav_id - 1] != 1:
                    score += a_block_infeasible_penalty
                    uav_id = pick_best_compatible(g_idx)
                if proc_mat is not None:
                    score += float(proc_mat[g_idx][uav_id - 1])
                if prev_uav is not None and uav_id != prev_uav:
                    score += a_block_handoff_lambda
                prev_uav = uav_id
            return score

        def weighted_pick(choices: List[int], logits: List[float]) -> int:
            if len(choices) == 1:
                return choices[0]
            m = max(logits)
            ws = [math.exp(v - m) for v in logits]
            return random.choices(choices, weights=ws, k=1)[0]

        def assign_block_random(
            A_target: List[int],
            pos_list: List[int],
            parent_union: set,
        ) -> None:
            prev_uav = None
            for pos in pos_list:
                g_idx = active_tasks[pos]
                compat = compat_uavs(g_idx)
                if not compat:
                    A_target[pos] = random.randint(1, num_uavs)
                    prev_uav = A_target[pos]
                    continue
                if random.random() < a_block_uniform_prob:
                    chosen = random.choice(compat)
                else:
                    logits = []
                    for u in compat:
                        proc = float(proc_mat[g_idx][u - 1]) if proc_mat is not None else 0.0
                        val = -(proc / a_block_tau)
                        if prev_uav is not None and u == prev_uav:
                            val += a_block_eta_keep
                        if u in parent_union:
                            val += a_block_zeta_parent
                        logits.append(val)
                    chosen = weighted_pick(compat, logits)
                A_target[pos] = chosen
                prev_uav = chosen

        pos_by_task = {g_idx: pos for pos, g_idx in enumerate(active_tasks)}
        target_blocks: List[Tuple[int, List[int]]] = []
        for tid, tasks in self.helper.target_to_tasks_map.items():
            if tid - 1 < 0 or tid - 1 >= len(T) or T[tid - 1] != 1:
                continue
            pos_list = [pos_by_task[g] for g in tasks if g in pos_by_task]
            if pos_list:
                target_blocks.append((tid, pos_list))

        A_new = A1[:]
        for _, pos_list in target_blocks:
            parent_union = set()
            for pos in pos_list:
                g_idx = active_tasks[pos]
                u1 = A1[pos]
                u2 = A2[pos]
                if 1 <= u1 <= num_uavs and feasible_matrix[g_idx][u1 - 1] == 1:
                    parent_union.add(u1)
                if 1 <= u2 <= num_uavs and feasible_matrix[g_idx][u2 - 1] == 1:
                    parent_union.add(u2)

            if random.random() < a_block_random_ratio:
                assign_block_random(A_new, pos_list, parent_union)
                continue

            s1 = block_score(A1, pos_list)
            s2 = block_score(A2, pos_list)
            if abs(s1 - s2) <= 1e-9 and random.random() < a_block_tie_random_prob:
                use_parent1 = random.random() < 0.5
            else:
                use_parent1 = s1 <= s2

            src = A1 if use_parent1 else A2
            for pos in pos_list:
                g_idx = active_tasks[pos]
                u = src[pos]
                if 1 <= u <= num_uavs and feasible_matrix[g_idx][u - 1] == 1:
                    A_new[pos] = u
                else:
                    A_new[pos] = pick_best_compatible(g_idx)

        if random.random() < a_point_mut_prob and len(A_new) > 0:
            idx = random.randrange(len(A_new))
            g_idx = active_tasks[idx]
            compat = compat_uavs(g_idx)
            alternatives = [u for u in compat if u != A_new[idx]]
            if alternatives:
                A_new[idx] = random.choice(alternatives)

        # Order crossover variant for multiset P
        length = len(P1)
        if length > 1:
            P_new: List[Optional[int]] = [None] * length
            start, end = sorted(random.sample(range(length), 2))
            P_new[start:end] = P1[start:end]

            current_counts: Dict[int, int] = {}
            for tid in P_new[start:end]:
                if tid is not None:
                    current_counts[tid] = current_counts.get(tid, 0) + 1

            target_counts: Dict[int, int] = {}
            for tid in P1:
                target_counts[tid] = target_counts.get(tid, 0) + 1

            p2_idx = 0
            for i in range(length):
                if P_new[i] is not None:
                    continue
                filled = False
                while p2_idx < len(P2):
                    candidate = P2[p2_idx]
                    p2_idx += 1
                    have = current_counts.get(candidate, 0)
                    need = target_counts.get(candidate, 0)
                    if have < need:
                        P_new[i] = candidate
                        current_counts[candidate] = have + 1
                        filled = True
                        break
                if not filled:
                    for tid, need in target_counts.items():
                        have = current_counts.get(tid, 0)
                        if have < need:
                            P_new[i] = tid
                            current_counts[tid] = have + 1
                            filled = True
                            break
                if not filled:
                    P_new[i] = P1[i]
            P_fix = [int(tid) for tid in P_new if tid is not None]
        else:
            P_fix = P1[:]

        if random.random() < p_mut_prob and len(P_fix) > 1:
            P_mut = P_fix[:]
            i, j = random.sample(range(len(P_fix)), 2)
            P_mut[i], P_mut[j] = P_mut[j], P_mut[i]
            P_fix = P_mut

        return (T[:], A_new, P_fix)
