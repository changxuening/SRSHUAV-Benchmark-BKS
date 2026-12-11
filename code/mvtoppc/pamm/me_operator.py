import math
import random
from typing import List, Tuple, Dict, Any, Optional

from .accelerator import Accelerator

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
        num_uav = self.data["vehicle_count"]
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
        num_uavs = self.data["vehicle_count"]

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
        num_uavs = self.data["vehicle_count"]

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
        num_uavs = self.data["vehicle_count"]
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
    #         num_uavs = self.data["vehicle_count"]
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
        end_node = self.data["end_node"]

        def _tail_delta(candidate_uav: int) -> float:
            try:
                uav_idx = int(candidate_uav) - 1
                tail_node = int(tail_node_by_uav.get(int(candidate_uav), 0))
                travel_to = float(flight_time_matrix[uav_idx, tail_node, task_node])
                travel_back = float(flight_time_matrix[uav_idx, task_node, end_node])
                travel_old = float(flight_time_matrix[uav_idx, tail_node, end_node])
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
        num_uavs = self.data["vehicle_count"]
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
        num_uavs = self.data["vehicle_count"]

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
