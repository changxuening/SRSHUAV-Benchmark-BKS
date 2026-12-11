# File: src/algorithm/initialization.py
# Mixed initialization for (T, A, P) chromosomes following the latest paper design.
# - T layer: pick alpha targets using one of {MRF, SDF, BCR, RG}
# - A layer: assign activated subtasks using one of {random, efficiency, load_balance, spatiotemporal_greedy}
# - P layer: build priority using one of {random, profit_based, proc_time_based, spatiotemporal_cluster}

import random

import numpy as np

from .decode import TIME_TOLERANCE


class PopulationInitializer:
    def __init__(self, data, init_mode="mixed"):
        self.data = data
        raw_mode = str(init_mode or "mixed").strip().lower()
        if raw_mode in {"random", "random-only", "random_only"}:
            self.init_mode = "random_only"
        else:
            self.init_mode = "mixed"
        self.num_targets = len(data["target_rewards"])
        self.num_uavs = data["vehicle_count"]
        self.alpha_zero_prob = float(data.get("init_alpha_zero_prob", 0.1))
        if self.alpha_zero_prob < 0.0:
            self.alpha_zero_prob = 0.0
        if self.alpha_zero_prob > 1.0:
            self.alpha_zero_prob = 1.0

        # Precompute
        self.flight_time_matrix = data["flight_time_matrix"]  # [k, node, node]
        self._setup_helpers()
        self._precompute_t_scores()

    # ---------- helpers ----------
    def _setup_helpers(self):
        # target -> list of global task indices (0-based), in chain order
        self.target_to_tasks_map = {i + 1: [] for i in range(self.num_targets)}
        task_idx_counter = 0
        for i in range(self.num_targets):
            num_tasks_on_target = len(self.data["target_task_chains"][i])
            for j in range(num_tasks_on_target):
                self.target_to_tasks_map[i + 1].append(task_idx_counter + j)
            task_idx_counter += num_tasks_on_target

    def build_active_tasks(self, T):
        """
        给定目标选择向量 T，按目标顺序（1-based tid 升序）与链内顺序
        返回激活子任务全局索引，例如[1,2,3,6,7]
        """
        active = []
        for tid, tasks in self.target_to_tasks_map.items():
            if T[tid - 1] == 1:
                active.extend(tasks)
        return active

    def get_fixed_index(self, target_id, k, T):
        """
        Return the fixed index in A for the k-th subtask of target_id
        under the current T selection. k is 1-based.
        """
        tasks = self.target_to_tasks_map.get(target_id, [])
        if k < 1 or k > len(tasks):
            return None
        g_idx = tasks[k - 1]
        active_tasks = self.build_active_tasks(T)
        try:
            return active_tasks.index(g_idx)
        except ValueError:
            return None

    def _precompute_t_scores(self):
        """
        Precompute scores for MRF/SDF/BCR:
        - MRF: reward
        - SDF: average distance to other centers (use first subtask as center proxy)
        - BCR: reward / (kappa_i * D_i), kappa_i = 2 * |subtasks|
        """
        rewards = self.data["target_rewards"]
        target_center_node = {}
        for tid, tasks in self.target_to_tasks_map.items():
            if tasks:
                target_center_node[tid] = tasks[0] + 1  # node index (1-based)

        self.scores_mrf = []
        self.scores_sdf = []
        self.scores_bcr = []

        for i in range(self.num_targets):
            tid = i + 1
            node = target_center_node.get(tid)
            if node is None:
                avg_dist = float("inf")
            else:
                dists = []
                # to base
                dists.append(0.5 * (self.flight_time_matrix[0, 0, node] +
                                    self.flight_time_matrix[0, node, self.data["end_node"]]))
                # to other centers
                for j in range(self.num_targets):
                    if j == i:
                        continue
                    other_node = target_center_node.get(j + 1)
                    if other_node:
                        dists.append(self.flight_time_matrix[0, node, other_node])
                avg_dist = np.mean(dists) if dists else float("inf")

            self.scores_mrf.append((i, rewards[i]))
            self.scores_sdf.append((i, avg_dist))

            num_subtasks = len(self.data["target_task_chains"][i])
            kappa_i = 2 * num_subtasks if num_subtasks > 0 else 1
            d_i = avg_dist if avg_dist > 1e-6 else 1e-6
            bcr = rewards[i] / (kappa_i * d_i)
            self.scores_bcr.append((i, bcr))

    # ---------- T generation ----------
    def _generate_T(self):
        """
        alpha ~ Uniform{0|I|}
        pick heuristic in {MRF, SDF, BCR, RG}, select top alpha targets, produce T (0/1 list length |I|)
        """
        if random.random() < self.alpha_zero_prob:
            alpha = 0
        else:
            alpha = random.randint(1, self.num_targets)
        if self.init_mode == "random_only":
            selected = random.sample(range(self.num_targets), k=alpha)
            T = [0] * self.num_targets
            for idx in selected:
                T[idx] = 1
            return T
        heuristic = random.choices(["MRF", "SDF", "BCR", "RG"], weights=[0.2, 0.2, 0.2, 0.4], k=1)[0]

        if heuristic == "RG":
            selected = random.sample(range(self.num_targets), k=alpha)
        elif heuristic == "MRF":
            sorted_targets = sorted(self.scores_mrf, key=lambda x: x[1], reverse=True)
            selected = [idx for idx, _ in sorted_targets[:alpha]]
        elif heuristic == "SDF":
            sorted_targets = sorted(self.scores_sdf, key=lambda x: x[1])
            selected = [idx for idx, _ in sorted_targets[:alpha]]
        elif heuristic == "BCR":
            sorted_targets = sorted(self.scores_bcr, key=lambda x: x[1], reverse=True)
            selected = [idx for idx, _ in sorted_targets[:alpha]]
        else:
            selected = []

        T = [0] * self.num_targets
        for idx in selected:
            T[idx] = 1
        return T

    # ---------- A generation ----------
    def _assign_A_random(self, active_tasks):
        A = []
        for t in active_tasks:
            compat = [k for k in range(self.num_uavs) if self.data["matrix_task_uav_feasible"][t, k] == 1]
            if not compat:
                return None
            A.append(random.choice(compat) + 1)
        return A

    def _assign_A_efficiency(self, active_tasks, active_target_ids):
        """
        Work efficiency max: choose compatible UAV with minimal processing time p_jk; if previous subtask of same target
        is on a compatible UAV, allow keeping it when it ties/better.
        """
        A = []
        last_uav_for_target = {}
        for t, tid in zip(active_tasks, active_target_ids):
            compat = [k for k in range(self.num_uavs) if self.data["matrix_task_uav_feasible"][t, k] == 1]
            if not compat:
                return None
            best_uav = None
            best_time = float("inf")

            keep = last_uav_for_target.get(tid)
            if keep is not None and keep in compat:
                best_uav = keep
                best_time = self.data["matrix_proce_time"][t, keep]

            for k in compat:
                p = self.data["matrix_proce_time"][t, k]
                if p < best_time - 1e-9:
                    best_time = p
                    best_uav = k
            A.append(best_uav + 1)
            last_uav_for_target[tid] = best_uav
        return A

    def _assign_A_load_balance(self, active_tasks):
        """
        Load balance: pick compatible UAV with minimal current assigned processing load.
        """
        A = []
        load = [0.0] * self.num_uavs
        for t in active_tasks:
            compat = [k for k in range(self.num_uavs) if self.data["matrix_task_uav_feasible"][t, k] == 1]
            if not compat:
                return None
            random.shuffle(compat)
            best_uav = min(compat, key=lambda k: load[k])
            p = self.data["matrix_proce_time"][t, best_uav]
            load[best_uav] += p
            A.append(best_uav + 1)
        return A

    def _assign_A_spatiotemporal(self, active_tasks, active_target_ids):
        """
        Spatiotemporal greedy: build a visiting order of targets by nearest neighbor from base,
        assign each subtask choosing UAV minimizing (travel from its current pos + proc time).
        """
        # group remaining tasks per target (keep order)
        remaining_by_target = {}
        for t, tid in zip(active_tasks, active_target_ids):
            remaining_by_target.setdefault(tid, []).append(t)

        # initialize UAV state
        uav_loc = [0] * self.num_uavs
        A_pairs = []  # (task_idx, uav_id)

        # helper: representative node for a target
        def rep_node(tid):
            return self.target_to_tasks_map[tid][0] + 1

        current_node = 0  # start from base
        while remaining_by_target:
            # pick nearest target center
            best_tid = None
            best_dist = float("inf")
            for tid in remaining_by_target.keys():
                d = self.flight_time_matrix[0, current_node, rep_node(tid)]
                if d < best_dist:
                    best_dist = d
                    best_tid = tid
            # take next subtask of that target
            task_idx = remaining_by_target[best_tid].pop(0)
            if not remaining_by_target[best_tid]:
                remaining_by_target.pop(best_tid)

            task_node = task_idx + 1
            compat = [k for k in range(self.num_uavs) if self.data["matrix_task_uav_feasible"][task_idx, k] == 1]
            if not compat:
                return None
            best_uav = None
            best_cost = float("inf")
            for k in compat:
                travel = self.flight_time_matrix[k, uav_loc[k], task_node]
                proc = self.data["matrix_proce_time"][task_idx, k]
                cost = travel + proc
                if cost < best_cost - 1e-9:
                    best_cost = cost
                    best_uav = k
            # update chosen UAV state
            uav_loc[best_uav] = task_node
            A_pairs.append((task_idx, best_uav + 1))
            current_node = task_node  # for selecting next target

        # restore to active_tasks order
        assign_map = {t: u for t, u in A_pairs}
        return [assign_map[t] for t in active_tasks]

    def _generate_A(self, T):
        """
        Build active_tasks list (chain order within each selected target), then pick one A strategy.
        Returns (A, active_tasks, active_target_ids) or (None, None, None) on failure.
        """
        active_tasks = []
        active_target_ids = []
        for tid, tasks in self.target_to_tasks_map.items():
            if T[tid - 1] == 1:
                for t in tasks:
                    active_tasks.append(t)
                    active_target_ids.append(tid)
        if not active_tasks:
            return [], [], []
        if self.init_mode == "random_only":
            strategy = "random"
        else:
            strategy = random.choices(
                ["random", "efficiency", "balance", "spatiotemporal"],
                weights=[0.4, 0.2, 0.2, 0.2],
                k=1,
            )[0]
        if strategy == "random":
            A = self._assign_A_random(active_tasks)
        elif strategy == "efficiency":
            A = self._assign_A_efficiency(active_tasks, active_target_ids)
        elif strategy == "balance":
            A = self._assign_A_load_balance(active_tasks)
        else:
            A = self._assign_A_spatiotemporal(active_tasks, active_target_ids)

        if A is None:
            return None, None, None
        return A, active_tasks, active_target_ids

    # ---------- P generation ----------
    def _priority_random(self, active_target_ids):
        P = active_target_ids[:]
        random.shuffle(P)
        return P

    def _priority_profit(self, active_tasks, active_target_ids, A):
        rewards = self.data["target_rewards"]
        uav_to_targets = {}
        for t, tid, a in zip(active_tasks, active_target_ids, A):
            uav_to_targets.setdefault(a, []).append((tid, rewards[tid - 1]))
        P = []
        for uav in sorted(uav_to_targets.keys()):
            seq = sorted(uav_to_targets[uav], key=lambda x: x[1], reverse=True)
            P.extend([tid for tid, _ in seq])
        return P

    def _priority_proc_time(self, active_tasks, active_target_ids, A):
        uav_to_items = {}
        for t, tid, a in zip(active_tasks, active_target_ids, A):
            uav_to_items.setdefault(a, []).append((tid, self.data["matrix_proce_time"][t, a - 1]))
        P = []
        for uav in sorted(uav_to_items.keys()):
            seq = sorted(uav_to_items[uav], key=lambda x: x[1])
            P.extend([tid for tid, _ in seq])
        return P

    def _priority_spatiotemporal(self, active_tasks, active_target_ids, A):
        """
        时空聚类（修正版）：
        - 对每个 UAV，收集其负责的目标序列（带重复，如 [1,1,2,2]）。
        - 在该序列中，用最近邻原则选择下一个目标 best_tid（候选为当前剩余的唯一目标集）。
        - 选定 best_tid 后，将该 UAV 序列中所有 best_tid 一次性加入 P（出现次数等于子任务数）。
        - 从序列中移除这些 best_tid，更新当前位置为该目标代表节点，继续直到该 UAV 的序列耗尽。
        最终 P 的长度等于激活子任务总数，不会因多 UAV 承担同一目标而膨胀。
        """
        # 按 UAV 分组目标序列（带重复）
        uav_to_targets = {}
        for _, tid, a in zip(active_tasks, active_target_ids, A):
            uav_to_targets.setdefault(a, []).append(tid)

        P = []
        for a in sorted(uav_to_targets.keys()):
            seq = uav_to_targets[a][:]  # 该 UAV 的目标序列（带重复）
            current_node = 0  # 从基地出发

            while seq:
                # 当前候选的唯一目标集合
                candidate_tids = set(seq)

                # 最近邻选择
                best_tid = None
                best_dist = float("inf")
                for tid in candidate_tids:
                    rep_node = self.target_to_tasks_map[tid][0] + 1  # 用首个子任务节点作代表
                    d = self.flight_time_matrix[a - 1, current_node, rep_node]
                    if d < best_dist - 1e-9:
                        best_dist = d
                        best_tid = tid

                # 将该目标的所有出现次数一次性加入 P
                cnt = seq.count(best_tid)
                P.extend([best_tid] * cnt)

                # 从序列中移除该目标，更新当前位置
                seq = [tid for tid in seq if tid != best_tid]
                current_node = self.target_to_tasks_map[best_tid][0] + 1

        return P

    def _generate_P(self, active_tasks, active_target_ids, A):
        if self.init_mode == "random_only":
            return self._priority_random(active_target_ids)
        strategy = random.choice(["random", "profit", "proc", "spatiotemporal"])
        if strategy == "random":
            return self._priority_random(active_target_ids)
        if strategy == "profit":
            return self._priority_profit(active_tasks, active_target_ids, A)
        if strategy == "proc":
            return self._priority_proc_time(active_tasks, active_target_ids, A)
        return self._priority_spatiotemporal(active_tasks, active_target_ids, A)


    def constructive_seed(self):
        """Append full customers to feasible zero-departure routes, without waiting."""
        travel = self.data["travel"]
        limit = self.data["route_limit"]
        end = self.data["end_node"]
        durations = self.data["service_durations"]
        capability = self.data["matrix_task_uav_feasible"]
        tails = [0] * self.num_uavs
        clocks = [0.0] * self.num_uavs
        assignment = {}
        T = [0] * self.num_targets
        P = []

        def append_chain(chain, index, earliest, changes):
            if index == len(chain):
                return True
            task = chain[index]
            node = task + 1
            options = []
            for k in range(self.num_uavs):
                if not capability[task, k]:
                    continue
                arrival = clocks[k] + travel[tails[k]][node]
                finish = arrival + durations[task]
                if arrival + TIME_TOLERANCE < earliest or finish + travel[node][end] > limit + TIME_TOLERANCE:
                    continue
                delta = finish - clocks[k] + travel[node][end] - travel[tails[k]][end]
                options.append((delta * random.uniform(0.7, 1.3), k, finish))

            for _, k, finish in sorted(options):
                old_tail, old_clock = tails[k], clocks[k]
                tails[k], clocks[k] = node, finish
                changes.append(k + 1)
                if append_chain(chain, index + 1, finish, changes):
                    return True
                changes.pop()
                tails[k], clocks[k] = old_tail, old_clock
            return False

        # Preserve the initializer's mix of profit, distance, density, and random orderings.
        heuristic = random.choice((self.scores_mrf, self.scores_sdf, self.scores_bcr, None))
        customers = list(range(1, self.num_targets + 1))
        if heuristic is None:
            random.shuffle(customers)
        else:
            scores = {i + 1: value * random.uniform(0.7, 1.3) for i, value in heuristic}
            customers.sort(key=scores.__getitem__, reverse=heuristic is not self.scores_sdf)

        for tid in customers:
            chain = self.target_to_tasks_map[tid]
            changes = []
            if append_chain(chain, 0, 0.0, changes):
                T[tid - 1] = 1
                assignment.update(zip(chain, changes))
                P.extend([tid] * len(chain))
        return T, [assignment[task] for task in self.build_active_tasks(T)], P

    def iter_population(self, pop_size, constructive_ratio=0.2):
        """Yield mixed and constructive chromosomes incrementally for checkpoints."""
        if pop_size < 1:
            return
        yield [0] * self.num_targets, [], []
        constructive_n = round(pop_size * constructive_ratio) if self.init_mode == "mixed" else 0
        for _ in range(min(pop_size - 1, constructive_n)):
            yield self.constructive_seed()

        remaining = pop_size - 1 - min(pop_size - 1, constructive_n)
        while remaining:
            T = self._generate_T()
            A, active_tasks, active_target_ids = self._generate_A(T)
            if A is None:
                # Some inputs may contain customers with an unsupported task.
                T = [flag if all(self.data["matrix_task_uav_feasible"][task].any()
                                 for task in self.target_to_tasks_map[i + 1]) else 0
                     for i, flag in enumerate(T)]
                A, active_tasks, active_target_ids = self._generate_A(T)
            P = self._generate_P(active_tasks, active_target_ids, A)
            yield T, A, P
            remaining -= 1

    def generate_population(self, pop_size):
        return list(self.iter_population(pop_size))
