import math
import random
import re
from collections import Counter, OrderedDict
from copy import deepcopy
from typing import List, Dict, Any, Tuple, Optional
import time
from datetime import datetime
from pathlib import Path

# 假设这些模块在同一目录下，或者在 PYTHONPATH 中
try:
    from .initialization import PopulationInitializer
    from .decode import translate_encoding
    from .fitness import evaluate_chromosome, EvaluatedChromosome, dominates
    from .diagnostics.t_diversity import TLayerDiversityTracker, TRouteContributionTracker
    from .me_operator import EvolutionOperators, Chromosome
    from .accelerator import Accelerator
    from .local_search import (
        local_search_P,
        used_uav_bundle_swap,
        relay_pattern_consolidation,
    )
except ImportError:
    # 允许直接运行此文件用于测试
    from initialization import PopulationInitializer
    from decode import translate_encoding
    from fitness import evaluate_chromosome, EvaluatedChromosome, dominates
    from diagnostics.t_diversity import TLayerDiversityTracker, TRouteContributionTracker
    from src.algorithm.me_operator import EvolutionOperators, Chromosome
    from src.algorithm.accelerator import Accelerator
    from src.algorithm.local_search import (
        local_search_P,
        used_uav_bundle_swap,
        relay_pattern_consolidation,
    )

class MemeticAlgorithm:
    _TIME_VIOLATION_TYPES = {"TIME_WINDOW", "ENDURANCE", "PLANNING_HORIZON"}

    def __init__(self, data: Dict[str, Any], params: Dict[str, Any]):
        """
        Args:
            data: 问题数据对象
            params: 参数字典，包含 'pop_size', 'max_gens', 'p_T', 'time_limit' 等
        """
        self.data = data
        self.params = params
        self.method = str(params.get("method", "pamm")).strip().lower() or "pamm"
        self.basic_ma_mode = bool(params.get("basic_ma", False)) or self.method == "basic_ma"
        self.algorithm_name = str(params.get("algorithm_name", "PAMM")).strip() or "PAMM"
        self.H_val = params.get("H")
        if self.H_val is None:
            raise ValueError("MemeticAlgorithm requires params['H'] to be set explicitly (no default).")
        self.ablation_mode = str(params.get("ablation_mode", "full")).strip() or "full"
        self.ablation_label = str(params.get("ablation_label", self.ablation_mode)).strip() or self.ablation_mode
        self.init_mode = str(params.get("init_mode", "mixed")).strip().lower() or "mixed"
        self.evaluation_timing_mode = str(params.get("evaluation_timing_mode", "earliest")).strip().lower()
        if self.evaluation_timing_mode not in {"earliest", "lp"}:
            self.evaluation_timing_mode = "earliest"
        self.screening_timing_mode = str(params.get("screening_timing_mode", "earliest")).strip().lower()
        if self.screening_timing_mode not in {"earliest"}:
            self.screening_timing_mode = "earliest"
        self.use_timing_lp_cache = bool(params.get("use_timing_lp_cache", True))
        raw_cache_limit = params.get("timing_lp_cache_max_size", None)
        if raw_cache_limit in {None, "", 0, "0"}:
            self.timing_lp_cache_max_size = None
        else:
            self.timing_lp_cache_max_size = max(1, int(raw_cache_limit))
        self.timing_lp_tol = float(params.get("timing_lp_tol", 1e-6))
        
        # 初始化辅助类
        self.initializer = PopulationInitializer(data, init_mode=self.init_mode)
        # 复用 initializer 中的 helper (target_to_tasks_map 等)
        self.helper = self.initializer 
        self.ops = EvolutionOperators(data, self.helper)
        self.ops.set_rebuild_a_options(self.params)
        
        # 状态变量
        self.population = [] # 列表元素为字典 {'chrom': (T,A,P), 'fitness': float, 'feasible': bool}
        self.best_individual = None
        self.best_fitness = -99999
        self.best_evaluated: Optional[EvaluatedChromosome] = None
        self.best_feasible = -99999
        self.has_feasible = False
        self.history_best = []
        self._ub_cache = {}
        self._ub_ta_cache = OrderedDict()
        self._ub_ta_cache_limit = int(self.params.get("ta_ub_cache_limit", 5000))
        self.prune_calls = 0
        self.prune_hits = 0
        self.prune_ta_calls = 0
        self.prune_ta_hits = 0
        self.ls_calls = 0
        self.ls_neutral_skips = 0
        self.decoder_calls = 0
        self.feasible_decode_calls = 0
        self.infeasible_decode_calls = 0
        self.local_search_moves_accepted = 0
        self.sequencing_moves_attempted = 0
        self.assignment_moves_attempted = 0
        self.local_search_runtime_sec = 0.0
        self.generation_count = 0
        self.exact_calls = 0
        self.exact_success_count = 0
        self.exact_improvements = 0
        self.exact_candidate_generated_count = 0
        self.exact_candidate_accepted_count = 0
        self.exact_candidate_rejected_count = 0
        self.exact_candidate_rejection_reasons: Dict[str, int] = {}
        self.exact_candidate_eval_timing_modes: Dict[str, int] = {}
        self.exact_last_candidate_summary: Dict[str, Any] = {}
        self.exact_status_counts = {"stage2_exact": 0, "stage1_only": 0, "unavailable": 0}
        self.exact_improvement_counts = {"stage2_exact": 0, "stage1_only": 0}
        self.exact_time_total_sec = 0.0
        self.exact_time_by_status = {"stage2_exact": 0.0, "stage1_only": 0.0, "unavailable": 0.0}
        self.exact_distinct_T_candidates_count = 0
        self.exact_repeated_T_candidates_count = 0
        raw_exact_selection_mode = str(params.get("exact_selection_mode", "elite")).strip().lower()
        self.exact_selection_mode = "diverse_T" if raw_exact_selection_mode in {"diverse_t"} else "elite"
        self.exact_max_candidates_per_call = max(
            0,
            int(params.get("exact_max_candidates_per_call", params.get("exact_intensify_top_k", 1))),
        )
        self.exact_diverse_t_min_bucket_size = max(
            1,
            int(params.get("exact_diverse_t_min_bucket_size", 1)),
        )
        self.exact_diverse_t_rank_by = str(
            params.get("exact_diverse_t_rank_by", "best_rank_in_bucket")
        ).strip().lower()
        if self.exact_diverse_t_rank_by not in {"best_rank_in_bucket"}:
            self.exact_diverse_t_rank_by = "best_rank_in_bucket"
        self.exact_crossgen_dedup_enabled = bool(params.get("exact_crossgen_dedup_enabled", True))
        self.exact_seen_t_signatures = set()
        self.exact_skipped_seen_T_count = 0
        self._timing_lp_cache: "OrderedDict[Tuple[Any, ...], EvaluatedChromosome]" = OrderedDict()
        self.timing_lp_calls = 0
        self.timing_lp_cache_hits = 0
        self.timing_lp_cache_misses = 0
        self.timing_lp_total_time = 0.0
        self.timing_lp_infeasible_after_decoder_feasible_count = 0
        self.timing_lp_warning_count = 0
        self.timing_lp_numerical_warning_count = 0
        self.timing_lp_serious_warning_count = 0
        self.a_ls_attempts = 0
        self.a_ls_ub_prunes = 0
        self.a_ls_lb_prunes = 0
        self.a_ls_evals = 0
        self.a_ls_gen_attempts = 0
        self.a_ls_gen_ub_prunes = 0
        self.a_ls_gen_lb_prunes = 0
        self.a_ls_gen_evals = 0
        self.ls_sampled_feasible = 0
        self.ls_sampled_infeasible = 0
        self.use_tight_ub = self.params.get("use_tight_ub", True)
        self.deprecated_config_warnings: List[str] = []
        if "ap_t_perturb_prob" in self.params:
            warning_msg = (
                "ap_t_perturb_prob is deprecated and ignored; "
                "fixed-T refinement no longer changes T."
            )
            self.deprecated_config_warnings.append(warning_msg)
            if bool(self.params.get("verbose", False)):
                print(f"Warning: {warning_msg}")
        self.ls_top_k = self.params.get("ls_top_k", 0)  # 优先使用绝对数量
        self.ls_ratio = self.params.get("ls_ratio", 0.0)  # 或使用比例，例如 0.1 表示前 10%
        self.local_search_every = max(1, int(self.params.get("local_search_every", 1)))
        self.quality_early_stop_enabled = bool(self.params.get("quality_early_stop_enabled", False))
        self.quality_early_stop_min_gen_ratio = max(
            0.0, float(self.params.get("quality_early_stop_min_gen_ratio", 0.35))
        )
        self.quality_early_stop_min_gen_abs = max(
            0, int(self.params.get("quality_early_stop_min_gen_abs", 20))
        )
        self.quality_early_stop_patience_ratio = max(
            0.0, float(self.params.get("quality_early_stop_patience_ratio", 0.30))
        )
        self.quality_early_stop_patience_abs = max(
            0, int(self.params.get("quality_early_stop_patience_abs", 0))
        )
        self.quality_early_stop_last_improve_gen = 0
        self.quality_early_stop_triggered = False
        self.quality_early_stop_gen: Optional[int] = None
        self.quality_early_stop_reason = ""
        # 局部搜索概率调度（精英概率更高，但非精英也有机会）
        self.ls_prob_best = float(self.params.get("ls_prob_best", 0.8))
        self.ls_prob_worst = float(self.params.get("ls_prob_worst", 0.1))
        self.ls_prob_power = float(self.params.get("ls_prob_power", 1.5))
        self.ls_prob_infeasible_boost = float(self.params.get("ls_prob_infeasible_boost", 0.15))
        self.ls_prob_best = max(0.0, min(1.0, self.ls_prob_best))
        self.ls_prob_worst = max(0.0, min(1.0, self.ls_prob_worst))
        if self.ls_prob_best < self.ls_prob_worst:
            self.ls_prob_best, self.ls_prob_worst = self.ls_prob_worst, self.ls_prob_best
        self.ls_prob_power = max(0.1, self.ls_prob_power)
        self.ls_prob_infeasible_boost = max(0.0, min(1.0, self.ls_prob_infeasible_boost))
        self.ls_enable_p = bool(self.params.get("ls_enable_p", True))
        self.ls_enable_a = bool(self.params.get("ls_enable_a", True))
        self.ls_enable_relay = bool(self.params.get("ls_enable_relay", True))
        raw_neutral_filter = self.params.get("neutral_filter_enabled", True)
        if isinstance(raw_neutral_filter, str):
            self.neutral_filter_enabled = raw_neutral_filter.strip().lower() not in {"0", "false", "no", "off"}
        else:
            self.neutral_filter_enabled = bool(raw_neutral_filter)
        self.fixed_t_refinement_enabled = bool(self.params.get("fixed_t_refinement_enabled", True))
        self.restricted_milp_enabled = bool(self.params.get("restricted_milp_enabled", True))
        if self.basic_ma_mode:
            # Basic-MA keeps the standard MA framework but disables PAMM-specific modules.
            self.neutral_filter_enabled = False
            self.fixed_t_refinement_enabled = False
            self.restricted_milp_enabled = False
            self.quality_early_stop_enabled = False
        self.p_ls_calls = 0
        self.p_ls_improvement_count = 0
        self.p_ls_neutral_skipped_count = 0
        self.a_ls_calls = 0
        self.a_ls_improvement_count = 0
        self.relay_consolidation_calls = 0
        self.relay_consolidation_improvement_count = 0
        self.t_tournament_k = max(2, int(self.params.get("t_tournament_k", 2)))
        self.random_survivor_ratio = float(self.params.get("random_survivor_ratio", 0.1))
        self.random_survivor_ratio = max(0.0, min(0.5, self.random_survivor_ratio))
        self.t_bucket_survivor_cap_ratio = float(self.params.get("t_bucket_survivor_cap_ratio", 1.0))
        if not math.isfinite(self.t_bucket_survivor_cap_ratio) or self.t_bucket_survivor_cap_ratio <= 0.0:
            self.t_bucket_survivor_cap_ratio = 1.0
        self.t_bucket_survivor_cap_ratio = min(1.0, self.t_bucket_survivor_cap_ratio)
        self.ub_disable_gens = max(0, int(self.params.get("ub_disable_gens", 10)))
        self._ub_prune_enabled = True
        # Legacy/optional virtual-fitness warmup is disabled by default in mainline.
        self.vf_warmup_gens = max(0, int(self.params.get("vf_warmup_gens", 0)))
        self.vf_bonus_scale = float(self.params.get("vf_bonus_scale", 30.0))
        self.vf_beta = max(0.1, float(self.params.get("vf_beta", 3.0)))
        self.vf_protect_ratio = float(self.params.get("vf_protect_ratio", 0.0))
        self.vf_protect_ratio = max(0.0, min(0.3, self.vf_protect_ratio))
        self.a_ls_inject_prob = max(0.0, min(1.0, float(self.params.get("a_ls_inject_prob", 0.4))))
        self.a_inject_trials = max(1, int(self.params.get("a_inject_trials", 6)))
        self.a_inject_mut_prob = max(0.0, min(1.0, float(self.params.get("a_inject_mut_prob", 0.25))))
        self.a_inject_max_flips = max(1, int(self.params.get("a_inject_max_flips", 3)))
        self.a_inject_prefer_unused_prob = max(0.0, min(1.0, float(self.params.get("a_inject_prefer_unused_prob", 0.7))))
        self.a_inject_first_improve = bool(self.params.get("a_inject_first_improve", True))
        self.a_inject_accept_infeasible = bool(self.params.get("a_inject_accept_infeasible", False))
        self.log_explore_metrics = bool(self.params.get("log_explore_metrics", True))
        # Explore-route T generation mode:
        # - baseline: uniform crossover + bit mutation
        # - tcwc: target-cluster weighted crossover
        # - hybrid: mix by tcwc_prob
        self.explore_t_mode = str(self.params.get("explore_t_mode", "baseline")).strip().lower()
        if self.explore_t_mode not in {"baseline", "tcwc", "hybrid"}:
            self.explore_t_mode = "baseline"
        self.tcwc_prob = max(0.0, min(1.0, float(self.params.get("tcwc_prob", 0.5))))
        self.t_mut_prob = max(0.0, min(1.0, float(self.params.get("t_mut_prob", 0.05))))
        self.tcwc_cluster_ratio_min = max(0.0, min(1.0, float(self.params.get("tcwc_cluster_ratio_min", 0.2))))
        self.tcwc_cluster_ratio_max = max(
            self.tcwc_cluster_ratio_min,
            min(1.0, float(self.params.get("tcwc_cluster_ratio_max", 0.3))),
        )
        self.tcwc_weight_alpha = max(0.0, min(1.0, float(self.params.get("tcwc_weight_alpha", 0.65))))
        self.tcwc_risk_beta = max(0.0, float(self.params.get("tcwc_risk_beta", 0.2)))
        self.tcwc_seed_from_p1 = max(0.0, min(1.0, float(self.params.get("tcwc_seed_from_p1", 0.45))))
        self.tcwc_seed_from_p2 = max(0.0, min(1.0, float(self.params.get("tcwc_seed_from_p2", 0.35))))
        self.tcwc_score_temp = max(1e-6, float(self.params.get("tcwc_score_temp", 1.0)))
        self.tcwc_min_parent_prob = max(0.0, min(0.49, float(self.params.get("tcwc_min_parent_prob", 0.1))))
        self.t_explore_move_mix = dict(
            self.params.get(
                "t_explore_move_mix",
                {"recombine": 0.70, "local": 0.20, "ruin_recreate": 0.10},
            )
        )
        self.t_local_move_mix = dict(
            self.params.get(
                "t_local_move_mix",
                {"add": 0.35, "drop": 0.25, "swap": 0.40},
            )
        )
        # Keep conditional mode available for ablation, but clean baseline defaults to OFF.
        self.t_maturation_enabled = bool(self.params.get("t_maturation_enabled", False))
        self.t_maturation_mode = str(self.params.get("t_maturation_mode", "off")).strip().lower()
        if self.t_maturation_mode not in {"off", "full", "conditional"}:
            self.t_maturation_mode = "off"
        if self.t_maturation_mode == "off":
            self.t_maturation_enabled = False
        legacy_variants = max(1, int(self.params.get("t_maturation_variants", 3)))
        self.t_maturation_variants_full = max(
            1, int(self.params.get("t_maturation_variants_full", legacy_variants))
        )
        self.t_maturation_variants_conditional = max(
            1, int(self.params.get("t_maturation_variants_conditional", 2))
        )
        self.t_maturation_variants_ruin = max(
            1, int(self.params.get("t_maturation_variants_ruin", 3))
        )
        self.t_maturation_lp_top_q = max(1, int(self.params.get("t_maturation_lp_top_q", 2)))
        self.t_maturation_hamming_threshold = max(
            0, int(self.params.get("t_maturation_hamming_threshold", 2))
        )
        self.t_maturation_only_for_novel_T = bool(
            self.params.get("t_maturation_only_for_novel_T", True)
        )
        self.t_rr_min_remove = max(1, int(self.params.get("t_rr_min_remove", 1)))
        self.t_rr_max_remove = max(self.t_rr_min_remove, int(self.params.get("t_rr_max_remove", 3)))
        self.t_candidate_pool_size = max(1, int(self.params.get("t_candidate_pool_size", 5)))
        self.t_score_noise = max(0.0, float(self.params.get("t_score_noise", 0.10)))
        # T-UB 剪枝缓冲（降低“硬阈值”导致的过度剪枝）
        self.t_ub_slack_ratio_start = max(0.0, float(self.params.get("t_ub_slack_ratio_start", 0.15)))
        self.t_ub_slack_ratio_end = max(0.0, float(self.params.get("t_ub_slack_ratio_end", 0.03)))
        self.t_diversity_every = max(0, int(self.params.get("t_diversity_every", 10)))
        self.t_diversity_history = []
        self.t_diversity_artifacts: Dict[str, str] = {}
        self.t_diversity_tracker: Optional[TLayerDiversityTracker] = None
        self.t_route_contribution_artifacts: Dict[str, str] = {}
        self.t_route_tracker: Optional[TRouteContributionTracker] = None
        self.fixed_t_children_generated = 0
        self.fixed_t_children_changed_T_count = 0
        self.t_move_recombine_count = 0
        self.t_move_local_count = 0
        self.t_move_ruin_recreate_count = 0
        self.t_move_local_add_count = 0
        self.t_move_local_drop_count = 0
        self.t_move_local_swap_count = 0
        self.t_maturation_calls = 0
        self.t_maturation_variants_built = 0
        self.t_maturation_variants_evaluated = 0
        self.t_maturation_best_not_first_count = 0
        self.t_maturation_conditional_triggered_count = 0
        self.t_maturation_skipped_existing_T_count = 0
        self.t_maturation_skipped_low_hamming_count = 0
        self.t_maturation_lp_saved_estimate = 0

    def _compute_min_proc(self, T: List[int]) -> float:
        """所选任务的最小处理时间之和（每个子任务取最小可行处理时间）。"""
        if "matrix_proce_time" not in self.data or "matrix_task_uav_feasible" not in self.data:
            return 0.0
        proc_mat = self.data["matrix_proce_time"]
        feasible = self.data["matrix_task_uav_feasible"]
        total = 0.0
        for tid, val in enumerate(T):
            if val != 1:
                continue
            for g_idx in self.helper.target_to_tasks_map[tid + 1]:
                feas_uavs = feasible[g_idx]
                if feas_uavs is None or len(feas_uavs) == 0:
                    continue
                # 可行 UAV 的处理时间最小值
                mins = [
                    proc_mat[g_idx, k]
                    for k in range(proc_mat.shape[1])
                    if feasible[g_idx, k] == 1
                ]
                if mins:
                    total += min(mins)
        return total

    def _compute_mst_weight(self, nodes: List[int]) -> float:
        """
        使用 Prim 计算基于最短飞行时间的 MST 权重。
        nodes 为节点索引（含 0 基地；任务节点用 g_idx+1）。
        """
        if len(nodes) <= 1:
            return 0.0
        ftm = getattr(self.initializer, "flight_time_matrix", None)
        if ftm is None:
            return 0.0
        num_nodes = len(nodes)
        # 预计算跨 UAV 的最短距离
        def dist(a: int, b: int) -> float:
            # flight_time_matrix 维度 [uav, from, to]
            # 取所有 UAV 中的最小飞行时间
            return float(ftm[:, a, b].min())

        in_mst = [False] * num_nodes
        key = [float("inf")] * num_nodes
        key[0] = 0.0
        total = 0.0
        for _ in range(num_nodes):
            u = -1
            min_val = float("inf")
            for i in range(num_nodes):
                if not in_mst[i] and key[i] < min_val:
                    min_val = key[i]
                    u = i
            if u == -1:
                break
            in_mst[u] = True
            total += key[u]
            for v in range(num_nodes):
                if not in_mst[v]:
                    w = dist(nodes[u], nodes[v])
                    if w < key[v]:
                        key[v] = w
        return total

    def _compute_mst_weight_uav(self, uav_idx: int, nodes: List[int]) -> float:
        """
        UAV-specific MST weight using symmetric min distance on that UAV's matrix.
        """
        if len(nodes) <= 1:
            return 0.0
        ftm = getattr(self.initializer, "flight_time_matrix", None)
        if ftm is None:
            return 0.0
        num_nodes = len(nodes)

        def dist(a: int, b: int) -> float:
            d1 = float(ftm[uav_idx, a, b])
            d2 = float(ftm[uav_idx, b, a])
            return d1 if d1 < d2 else d2

        in_mst = [False] * num_nodes
        key = [float("inf")] * num_nodes
        key[0] = 0.0
        total = 0.0
        for _ in range(num_nodes):
            u = -1
            min_val = float("inf")
            for i in range(num_nodes):
                if not in_mst[i] and key[i] < min_val:
                    min_val = key[i]
                    u = i
            if u == -1:
                break
            in_mst[u] = True
            total += key[u]
            for v in range(num_nodes):
                if not in_mst[v]:
                    w = dist(nodes[u], nodes[v])
                    if w < key[v]:
                        key[v] = w
        return total

    def _compute_ub_tight(self, T: List[int]) -> float:
        """
        较紧的结构化上界：奖励和 - h_min*(sum_min_proc + MST_weight)
        - sum_min_proc: 所选子任务的最小处理时间之和
        - MST_weight: 基于最短飞行时间的 MST（节点为基地+每个目标代表节点）
        缺少数据时回退为奖励和。
        """
        rewards = self.data.get("target_rewards", [])
        reward_sum = sum(rewards[i] for i, v in enumerate(T) if v == 1)
        if not self.use_tight_ub:
            return reward_sum

        uav_costs = self.data.get("uav_costs")
        if uav_costs is None or len(uav_costs) == 0:
            return reward_sum
        h_min = min(uav_costs)

        # 处理时间下界
        proc_min = self._compute_min_proc(T)

        # MST 下界：节点=基地(0)+每个被选目标的代表节点（取该目标首个子任务 g_idx+1）
        nodes = [0]
        for tid, val in enumerate(T):
            if val == 1:
                tasks = self.helper.target_to_tasks_map.get(tid + 1, [])
                if tasks:
                    nodes.append(tasks[0] + 1)
        mst_w = self._compute_mst_weight(nodes)

        ub_tight = reward_sum - h_min * (proc_min + mst_w)
        return ub_tight

    def _get_upper_bound(self, T: List[int]) -> float:
        key = tuple(T)
        if key in self._ub_cache:
            return self._ub_cache[key]
        try:
            ub_val = self._compute_ub_tight(T)
        except Exception:
            rewards = self.data.get('target_rewards', [])
            ub_val = sum(rewards[i] for i, v in enumerate(T) if v == 1)
        self._ub_cache[key] = ub_val
        return ub_val

    def _get_t_ub_slack(self, gen: int) -> float:
        """
        Generation-aware UB slack for T pruning.
        Early generations use larger slack (more exploration),
        then anneal to a smaller slack.
        """
        max_gens = max(1, int(self.params.get("max_gens", 1)))
        if max_gens <= 1:
            progress = 1.0
        else:
            progress = max(0.0, min(1.0, (gen - 1) / float(max_gens - 1)))
        ratio = self.t_ub_slack_ratio_start + (
            self.t_ub_slack_ratio_end - self.t_ub_slack_ratio_start
        ) * progress
        return max(0.0, ratio) * max(1.0, abs(float(self.best_feasible)))

    def _current_best_feasible_primary_obj(self) -> Optional[float]:
        """
        Return incumbent feasible F1 for UB-based pruning.
        None means no feasible incumbent is available yet.
        """
        if self.best_evaluated is not None and self.best_evaluated.feasible:
            primary = self.best_evaluated.primary_obj
            if primary is not None:
                return float(primary)
        if self.has_feasible:
            # Fallback to legacy field populated from feasible evaluations.
            return float(self.best_feasible)
        return None

    def _compute_ub_ta(self, T: List[int], A: List[int]) -> float:
        """
        Upper bound for fixed (T, A): reward_sum - sum_k h_k * (proc_sum_k + mst_k).
        Falls back to reward_sum if data is missing or structure mismatched.
        """
        rewards = self.data.get("target_rewards", [])
        reward_sum = sum(rewards[i] for i, v in enumerate(T) if v == 1)
        uav_costs = self.data.get("uav_costs")
        proc_mat = self.data.get("matrix_proce_time")
        ftm = getattr(self.initializer, "flight_time_matrix", None)
        if uav_costs is None or proc_mat is None or ftm is None:
            return reward_sum

        active_tasks = self.helper.build_active_tasks(T)
        if len(active_tasks) != len(A):
            return reward_sum

        num_uavs = len(uav_costs)
        uav_tasks = {k: [] for k in range(num_uavs)}
        proc_sum = [0.0] * num_uavs
        for pos, g_idx in enumerate(active_tasks):
            uav_idx = A[pos] - 1
            if uav_idx < 0 or uav_idx >= num_uavs:
                continue
            uav_tasks[uav_idx].append(g_idx)
            proc_sum[uav_idx] += float(proc_mat[g_idx, uav_idx])

        total_cost_lb = 0.0
        for k, tasks in uav_tasks.items():
            if not tasks:
                continue
            nodes = [0] + [g_idx + 1 for g_idx in tasks]
            mst_w = self._compute_mst_weight_uav(k, nodes)
            total_cost_lb += float(uav_costs[k]) * (proc_sum[k] + mst_w)

        return reward_sum - total_cost_lb

    def _get_upper_bound_ta(self, T: List[int], A: List[int]) -> float:
        key = (tuple(T), tuple(A))
        if key in self._ub_ta_cache:
            self._ub_ta_cache.move_to_end(key)
            return self._ub_ta_cache[key]
        try:
            ub_val = self._compute_ub_ta(T, A)
        except Exception:
            rewards = self.data.get("target_rewards", [])
            ub_val = sum(rewards[i] for i, v in enumerate(T) if v == 1)
        if self._ub_ta_cache_limit > 0:
            self._ub_ta_cache[key] = ub_val
            self._ub_ta_cache.move_to_end(key)
            if len(self._ub_ta_cache) > self._ub_ta_cache_limit:
                self._ub_ta_cache.popitem(last=False)
        return ub_val

    def _build_T_buckets(self):
        """
        将当前种群按 T (tuple) 分桶，供 AP 精修阶段选择父母。
        """
        buckets = {}
        for indiv in self.population:
            T_key = tuple(indiv['chrom'][0])
            buckets.setdefault(T_key, []).append(indiv)
        return buckets

    def _weighted_bucket_choice(self, buckets):
        total = sum(len(v) for v in buckets.values())
        if total == 0:
            return None
        r = random.randint(1, total)
        acc = 0
        for key, items in buckets.items():
            acc += len(items)
            if r <= acc:
                return key
        return None

    def _tournament_from_bucket(self, bucket, k=3):
        if not bucket:
            return None
        k = min(k, len(bucket))
        return max(random.sample(bucket, k), key=self._wrapper_rank_key)

    def _is_time_violation(self, violation: Any) -> bool:
        if not isinstance(violation, dict):
            return False
        return violation.get("type") in self._TIME_VIOLATION_TYPES

    def _compute_virtual_fitness(
        self,
        true_fitness: float,
        feasible_flag: bool,
        violation: Any,
        age: int,
    ) -> float:
        # 可行解不做虚拟抬升
        if feasible_flag:
            return true_fitness
        # 仅对时间类违约提供“新手保护”
        if not self._is_time_violation(violation):
            return true_fitness
        if age >= self.vf_warmup_gens:
            return true_fitness

        detail = violation.get("detail", {}) if isinstance(violation, dict) else {}
        scheduled = float(violation.get("scheduled_count", 0.0)) if isinstance(violation, dict) else 0.0
        required = float(violation.get("num_required_tasks", 0.0)) if isinstance(violation, dict) else 0.0
        rho = scheduled / required if required > 0 else 0.0
        rho = max(0.0, min(1.0, rho))

        vtype = violation.get("type") if isinstance(violation, dict) else None
        if vtype == "TIME_WINDOW":
            actual = float(detail.get("actual_delay", 0.0))
            bound = max(float(detail.get("max_delay", 0.0)), 1e-6)
            delta_norm = max(0.0, (actual - bound) / bound)
        elif vtype == "ENDURANCE":
            actual = float(detail.get("total_energy_drain", 0.0))
            bound = max(float(detail.get("max_endurance", 0.0)), 1e-6)
            delta_norm = max(0.0, (actual - bound) / bound)
        elif vtype == "PLANNING_HORIZON":
            actual = float(detail.get("return_time", 0.0))
            bound = max(float(detail.get("H", self.H_val)), 1e-6)
            delta_norm = max(0.0, (actual - bound) / bound)
        else:
            return true_fitness

        repair_potential = rho * math.exp(-self.vf_beta * delta_norm)
        age_factor = max(0.0, 1.0 - (float(age) / float(self.vf_warmup_gens)))
        bonus = self.vf_bonus_scale * repair_potential * age_factor
        virtual = true_fitness + bonus

        # 你指定的硬上限：virtual_fitness <= 0.5 * best_feasible
        if self.has_feasible:
            cap = 0.5 * self.best_feasible
            virtual = min(virtual, cap)
        return virtual

    def _refresh_individual_virtual(self, indiv: Dict[str, Any]) -> None:
        indiv["virtual_fitness"] = self._compute_virtual_fitness(
            true_fitness=float(indiv.get("fitness", -99999)),
            feasible_flag=bool(indiv.get("feasible", False)),
            violation=indiv.get("violation"),
            age=int(indiv.get("age", 0)),
        )

    def _refresh_population_virtual(self) -> None:
        for indiv in self.population:
            self._refresh_individual_virtual(indiv)

    def _sample_explore_t_candidate(
        self,
        p1_chrom: Chromosome,
        p2_chrom: Chromosome,
    ) -> Tuple[List[int], str]:
        """
        Sample one T candidate for explore route.
        Returns (T_new, source_tag).
        """
        move_mix = dict(self.t_explore_move_mix or {})
        recombine_w = max(0.0, float(move_mix.get("recombine", 0.0)))
        local_w = max(0.0, float(move_mix.get("local", 0.0)))
        rr_w = max(0.0, float(move_mix.get("ruin_recreate", 0.0)))
        total = recombine_w + local_w + rr_w
        if total <= 1e-12:
            recombine_w, local_w, rr_w = 0.5, 0.3, 0.2
            total = 1.0
        r = random.random() * total
        if r < recombine_w:
            move_type = "recombine"
        elif r < recombine_w + local_w:
            move_type = "local"
        else:
            move_type = "ruin_recreate"

        if move_type == "local":
            seed_chrom = p1_chrom if random.random() < 0.5 else p2_chrom
            T_new, local_type = self.ops.make_T_local_move(
                seed_chrom[0],
                rng=random,
                move_mix=self.t_local_move_mix,
                candidate_pool_size=self.t_candidate_pool_size,
                score_noise=self.t_score_noise,
            )
            self.t_move_local_count += 1
            if local_type == "add":
                self.t_move_local_add_count += 1
            elif local_type == "drop":
                self.t_move_local_drop_count += 1
            elif local_type == "swap":
                self.t_move_local_swap_count += 1
            return T_new, f"local_{local_type}"

        if move_type == "ruin_recreate":
            seed_chrom = p1_chrom if random.random() < 0.5 else p2_chrom
            T_new = self.ops.make_T_ruin_recreate(
                seed_chrom[0],
                rng=random,
                min_remove=self.t_rr_min_remove,
                max_remove=self.t_rr_max_remove,
                candidate_pool_size=self.t_candidate_pool_size,
                score_noise=self.t_score_noise,
            )
            self.t_move_ruin_recreate_count += 1
            return T_new, "ruin_recreate"

        mode = self.explore_t_mode
        use_tcwc = False
        if mode == "tcwc":
            use_tcwc = True
        elif mode == "hybrid":
            use_tcwc = (random.random() < self.tcwc_prob)

        self.t_move_recombine_count += 1
        if use_tcwc:
            T_new, _ = self.ops.crossover_T_tcwc(
                p1_chrom,
                p2_chrom,
                cluster_ratio_min=self.tcwc_cluster_ratio_min,
                cluster_ratio_max=self.tcwc_cluster_ratio_max,
                weight_alpha=self.tcwc_weight_alpha,
                risk_beta=self.tcwc_risk_beta,
                p_seed_from_p1=self.tcwc_seed_from_p1,
                p_seed_from_p2=self.tcwc_seed_from_p2,
                score_temp=self.tcwc_score_temp,
                min_parent_prob=self.tcwc_min_parent_prob,
                p_mut=self.t_mut_prob,
                use_weight_cache=True,
            )
            return T_new, "tcwc"

        T1 = p1_chrom[0]
        T2 = p2_chrom[0]
        T_new = self.ops.crossover_T(T1, T2)
        T_new = self.ops.mutate_T(T_new, p_mut=self.t_mut_prob)
        return T_new, "baseline"

    def _build_explore_ap_variants(
        self,
        T_new: List[int],
        p1_chrom: Chromosome,
        p2_chrom: Chromosome,
        max_variants: Optional[int] = None,
    ) -> List[Chromosome]:
        """
        Build a small set of A/P variants under a fixed T_new for explore-route maturation.
        """
        max_variants = max(1, int(max_variants if max_variants is not None else self.t_maturation_variants_full))
        variants: List[Chromosome] = []

        # Variant 1: current parent-inheritance rebuild.
        v1 = self.ops.rebuild_AP_for_T(T_new, p1_chrom, p2_chrom)
        variants.append(v1)
        if len(variants) >= max_variants:
            return variants[:max_variants]

        # Seed a second parental rebuild to provide diversity in A/P generation.
        v2_seed = self.ops.rebuild_AP_for_T(T_new, p2_chrom, p1_chrom)

        # Variant 2: efficiency-oriented AP refinement (deterministic leaning).
        v2 = self.ops.generate_AP_refine(
            v1,
            v2_seed,
            a_block_random_ratio=0.0,
            a_block_uniform_prob=0.0,
            a_block_tie_random_prob=0.0,
            a_point_mut_prob=0.0,
            p_mut_prob=0.0,
        )
        variants.append(v2)
        if len(variants) >= max_variants:
            return variants[:max_variants]

        # Variant 3: load-balanced/randomized AP refinement.
        v3 = self.ops.generate_AP_refine(
            v1,
            v2_seed,
            a_block_random_ratio=0.85,
            a_block_uniform_prob=0.2,
            a_block_tie_random_prob=0.5,
            a_point_mut_prob=0.2,
            p_mut_prob=0.35,
        )
        variants.append(v3)

        # If caller asks for >3 variants, keep lightweight randomized refinements.
        while len(variants) < max_variants:
            variants.append(
                self.ops.generate_AP_refine(
                    v1,
                    v2_seed,
                    a_block_random_ratio=0.7,
                    a_block_uniform_prob=0.2,
                    a_block_tie_random_prob=0.4,
                    a_point_mut_prob=0.15,
                    p_mut_prob=0.25,
                )
            )
        return variants[:max_variants]

    @staticmethod
    def _explore_move_type_from_source(source_tag: Optional[str]) -> str:
        src = str(source_tag or "").lower()
        if src == "ruin_recreate":
            return "ruin_recreate"
        if src.startswith("local_"):
            return "local"
        return "recombine"

    def _maturation_variant_budget(
        self,
        *,
        is_novel_t: bool,
        hamming_from_parent: int,
        move_type: str,
    ) -> Tuple[int, str]:
        """
        Decide how many A/P variants to build for one accepted explore-T candidate.
        Returns (variant_budget, reason_tag).
        """
        if (not self.t_maturation_enabled) or self.t_maturation_mode == "off":
            return 1, "disabled"
        if self.t_maturation_mode == "full":
            return int(self.t_maturation_variants_full), "full"

        # conditional mode
        if self.t_maturation_only_for_novel_T and not is_novel_t:
            return 1, "existing_T"
        if move_type == "ruin_recreate" and is_novel_t:
            return int(self.t_maturation_variants_ruin), "conditional_ruin"
        if is_novel_t and hamming_from_parent >= int(self.t_maturation_hamming_threshold):
            return int(self.t_maturation_variants_conditional), "conditional_hamming"
        if not is_novel_t:
            return 1, "existing_T"
        return 1, "low_hamming"

    def _fast_infeasible_lb_ta(self, T: List[int], A: List[int], active_tasks: List[int]) -> bool:
        """
        Fast necessary-condition check under fixed (T, A):
        per-UAV lower bound = processing sum + UAV-specific MST weight.
        If this LB already exceeds UAV endurance or horizon H, the assignment is impossible.
        """
        proc_mat = self.data.get("matrix_proce_time")
        max_flight = self.data.get("max_flight_times")
        if proc_mat is None or max_flight is None:
            return False

        num_uavs = len(max_flight)
        tasks_by_uav = {k: [] for k in range(num_uavs)}
        proc_sum = [0.0] * num_uavs
        for pos, g_idx in enumerate(active_tasks):
            uav_idx = A[pos] - 1
            if uav_idx < 0 or uav_idx >= num_uavs:
                return True
            tasks_by_uav[uav_idx].append(g_idx)
            proc_sum[uav_idx] += float(proc_mat[g_idx, uav_idx])

        for uav_idx, tasks in tasks_by_uav.items():
            if not tasks:
                continue
            nodes = [0] + [g_idx + 1 for g_idx in tasks]
            mst_w = self._compute_mst_weight_uav(uav_idx, nodes)
            lb = proc_sum[uav_idx] + mst_w
            if lb > float(max_flight[uav_idx]) + 1e-6:
                return True
            if lb > float(self.H_val) + 1e-6:
                return True
        return False

    def _mutate_A_feasible_injection(
        self,
        T: List[int],
        A_base: List[int],
        active_tasks: List[int],
    ) -> List[int]:
        """
        A_feasible_injection_mutation:
        mutate several A positions to feasible UAVs, preferring currently-unused UAVs.
        """
        feasible_matrix = self.data["matrix_task_uav_feasible"]
        num_uav = len(self.data["uav_costs"])
        A_new = A_base[:]
        used = set(A_new)

        cand_positions = [pos for pos in range(len(A_new)) if random.random() < self.a_inject_mut_prob]
        if not cand_positions and len(A_new) > 0:
            cand_positions = [random.randrange(len(A_new))]
        random.shuffle(cand_positions)
        cand_positions = cand_positions[: self.a_inject_max_flips]

        changed = False
        for pos in cand_positions:
            g_idx = active_tasks[pos]
            feasible_uavs = [
                u + 1
                for u in range(num_uav)
                if feasible_matrix[g_idx][u] == 1 and (u + 1) != A_new[pos]
            ]
            if not feasible_uavs:
                continue
            unused_feasible = [u for u in feasible_uavs if u not in used]
            if unused_feasible and random.random() < self.a_inject_prefer_unused_prob:
                new_uav = random.choice(unused_feasible)
            else:
                new_uav = random.choice(feasible_uavs)
            if new_uav != A_new[pos]:
                A_new[pos] = new_uav
                used.add(new_uav)
                changed = True
        if not changed:
            return A_base
        return A_new

    def _apply_A_injection_local_search(self, indiv: Dict[str, Any], ftm: Any, gen: Optional[int] = None) -> bool:
        """
        Apply A-feasible-injection local search on one individual with layered pruning:
        1) duplicate/no-op skip
        2) TA-UB prune
        3) fast LB infeasibility prune
        4) exact chromosome evaluation
        """
        T, A, P = indiv["chrom"]
        active_tasks = self.helper.build_active_tasks(T)
        if len(active_tasks) != len(A) or len(A) == 0:
            return False

        best_A = A[:]
        best_eval = self._wrapper_to_evaluated(indiv)
        local_best_feasible_primary = (
            float(best_eval.primary_obj)
            if best_eval.feasible and best_eval.primary_obj is not None
            else None
        )
        improved = False
        seen_A = {tuple(A)}

        for _ in range(self.a_inject_trials):
            cand_A = self._mutate_A_feasible_injection(T, best_A, active_tasks)
            if cand_A == best_A:
                continue
            a_key = tuple(cand_A)
            if a_key in seen_A:
                continue
            seen_A.add(a_key)

            self.a_ls_attempts += 1
            self.a_ls_gen_attempts += 1

            ub_val = self._get_upper_bound_ta(T, cand_A)
            # Prune against local incumbent feasible primary objective only.
            if local_best_feasible_primary is not None and ub_val < local_best_feasible_primary:
                self.a_ls_ub_prunes += 1
                self.a_ls_gen_ub_prunes += 1
                continue

            if self._fast_infeasible_lb_ta(T, cand_A, active_tasks):
                self.a_ls_lb_prunes += 1
                self.a_ls_gen_lb_prunes += 1
                continue

            candidate = (T[:], cand_A, P[:])
            cand_eval = self._evaluate_formal(candidate)
            self.a_ls_evals += 1
            self.a_ls_gen_evals += 1

            if self.a_inject_accept_infeasible:
                # Use lexicographic dominance for LS acceptance.
                should_accept = dominates(cand_eval, best_eval)
            else:
                # Use lexicographic dominance for LS acceptance.
                should_accept = cand_eval.feasible and dominates(cand_eval, best_eval)
            if should_accept:
                best_A = cand_A
                best_eval = cand_eval
                if cand_eval.feasible and cand_eval.primary_obj is not None:
                    local_best_feasible_primary = float(cand_eval.primary_obj)
                improved = True
                if self.a_inject_first_improve:
                    break

        if improved and best_eval is not None:
            updated_wrapper = self._wrap_evaluated(best_eval, age=indiv.get("age", 0))
            self._annotate_wrapper_origin(updated_wrapper, "local_search_A", gen)
            if self.t_route_tracker is not None:
                self.t_route_tracker.record_generated("local_search_A", updated_wrapper)
            indiv.update(updated_wrapper)
        return improved

    def _select_A_with_pruning(self, T: List[int], A_seed: List[int], P_seed: List[int]) -> List[int]:
        """
        Try multiple A mutations under fixed T, using TA-UB pruning.
        Keeps P unchanged (mutation handled elsewhere).
        """
        max_trials = self.params.get("ap_retry_max", 3)
        max_trials = max(1, int(max_trials))
        p_mut = self.params.get("ap_a_mut_prob", 0.1)
        if max_trials <= 1:
            if self._ub_prune_enabled:
                return A_seed
            return self.ops.mutate_A_structured((T, A_seed, P_seed), p_mut=p_mut)

        # Warmup period: disable TA-UB pruning and force exploration on A.
        if not self._ub_prune_enabled:
            last_A = A_seed
            for _ in range(max_trials):
                A_new = self.ops.mutate_A_structured((T, last_A, P_seed), p_mut=p_mut)
                if A_new != last_A:
                    return A_new
                last_A = A_new
            return A_seed

        best_A = None
        best_ub = float("-inf")
        accepted_A = None
        last_A = A_seed
        incumbent_feasible_primary = self._current_best_feasible_primary_obj()

        for attempt in range(max_trials):
            if attempt == 0:
                A_new = A_seed
            else:
                prev_A = last_A
                A_new = self.ops.mutate_A_structured((T, last_A, P_seed), p_mut=p_mut)
                if A_new == prev_A:
                    continue
            last_A = A_new

            if incumbent_feasible_primary is None:
                accepted_A = A_new
                break

            ub_val = self._get_upper_bound_ta(T, A_new)
            self.prune_ta_calls += 1
            # Prune against incumbent primary objective only.
            if ub_val < incumbent_feasible_primary:
                self.prune_ta_hits += 1
                if ub_val > best_ub:
                    best_ub = ub_val
                    best_A = A_new
                continue

            accepted_A = A_new
            break

        if accepted_A is None:
            accepted_A = best_A if best_A is not None else last_A
        return accepted_A

    def _produce_ap_child(self, buckets, gen: Optional[int] = None):
        """
        在同 T 桶内生成子代：桶权重按规模，桶内锦标赛。
        桶 size=1 时无性变异；size>=2 时常规 AP refine。
        """
        if not buckets:
            return None
        bucket_key = self._weighted_bucket_choice(buckets)
        if bucket_key is None:
            return None
        bucket = buckets[bucket_key]
        bucket_t = tuple(int(v) for v in bucket_key)

        if len(bucket) == 1:
            parent = bucket[0]
            child_chrom = self.ops.asexual_clone(parent['chrom'])
        else:
            parent1 = self._tournament_from_bucket(bucket)
            remaining = [ind for ind in bucket if ind is not parent1] or bucket
            parent2 = self._tournament_from_bucket(remaining)
            child_chrom = self.ops.generate_AP_refine(
                parent1['chrom'],
                parent2['chrom'],
                a_block_random_ratio=float(self.params.get("ap_a_block_random_ratio", 0.2)),
                a_block_handoff_lambda=float(self.params.get("ap_a_block_handoff_lambda", 0.3)),
                a_block_infeasible_penalty=float(self.params.get("ap_a_block_infeasible_penalty", 1000000.0)),
                a_block_tau=float(self.params.get("ap_a_block_tau", 8.0)),
                a_block_eta_keep=float(self.params.get("ap_a_block_eta_keep", 0.6)),
                a_block_zeta_parent=float(self.params.get("ap_a_block_zeta_parent", 0.3)),
                a_block_uniform_prob=float(self.params.get("ap_a_block_uniform_prob", 0.05)),
                a_block_tie_random_prob=float(self.params.get("ap_a_block_tie_random_prob", 0.3)),
                a_point_mut_prob=float(self.params.get("ap_a_point_mut_prob", 0.05)),
                p_mut_prob=float(self.params.get("ap_p_mut_prob", 0.2)),
            )

        T_child, A_child, P_child = child_chrom
        self.fixed_t_children_generated += 1
        if tuple(int(v) for v in T_child) != bucket_t:
            self.fixed_t_children_changed_T_count += 1
            raise RuntimeError("fixed_T_refinement_changed_T")
        A_child = self._select_A_with_pruning(T_child, A_child, P_child)
        child_chrom = (T_child, A_child, P_child)

        if not self.check_legality(child_chrom):
            return None
        if not Accelerator.check_capability_lemma(child_chrom, self.data, self.helper):
            return None
        return self._evaluate_and_wrap(
            child_chrom,
            origin_route="fixed_T_refine",
            origin_generation=gen,
        )

    def _build_timing_lp_cache_key(
        self,
        chrom: Chromosome,
        decode_res: Optional[Dict[str, Any]],
    ) -> Optional[Tuple[Any, ...]]:
        if not self.use_timing_lp_cache or self.evaluation_timing_mode != "lp":
            return None
        if not isinstance(decode_res, dict) or not bool(decode_res.get("is_feasible", False)):
            return None
        schedule = decode_res.get("schedule_details") or {}
        raw_paths = schedule.get("uav_paths") or {}
        route_key_parts: List[Tuple[int, Tuple[int, ...]]] = []
        for raw_uav, route in sorted(raw_paths.items(), key=lambda item: int(item[0])):
            try:
                uav_id = int(raw_uav) + 1
                route_tuple = tuple(int(task_idx) for task_idx in route)
            except Exception:
                return None
            route_key_parts.append((uav_id, route_tuple))
        T, A, _ = chrom
        return (
            float(self.H_val),
            tuple(int(v) for v in T),
            tuple(int(v) for v in A),
            tuple(route_key_parts),
        )

    def _decode_chromosome(self, chrom: Chromosome) -> Dict[str, Any]:
        """Decode one chromosome and update auditable decoder-call counters."""
        ftm = getattr(self.initializer, "flight_time_matrix", None)
        decode_res = translate_encoding(chrom, self.data, flight_time_matrix=ftm, H=self.H_val)
        self.decoder_calls += 1
        if isinstance(decode_res, dict) and bool(decode_res.get("is_feasible", False)):
            self.feasible_decode_calls += 1
        else:
            self.infeasible_decode_calls += 1
        return decode_res

    def _module_flags(self) -> Dict[str, bool]:
        return {
            "local_search": bool(self.ls_enable_p or self.ls_enable_a),
            "neutral_filter": bool(self.neutral_filter_enabled),
            "fixed_T_refinement": bool(self.fixed_t_refinement_enabled),
            "restricted_milp": bool(self.restricted_milp_enabled),
        }

    def _print_module_flags(self) -> None:
        flags = self._module_flags()
        print(
            "Module flags | local_search={local_search} | neutral_filter={neutral_filter} | "
            "fixed_T_refinement={fixed_T_refinement} | restricted_milp={restricted_milp}".format(**flags)
        )

    def _clone_evaluated_for_chrom(self, cached_eval: EvaluatedChromosome, chrom: Chromosome) -> EvaluatedChromosome:
        copied = deepcopy(cached_eval)
        return EvaluatedChromosome(
            chrom=chrom,
            feasible=bool(copied.feasible),
            primary_obj=copied.primary_obj,
            secondary_obj=copied.secondary_obj,
            rank_key=tuple(copied.rank_key),
            decode_result=deepcopy(copied.decode_result),
            violation_type=copied.violation_type,
            violation_value=float(copied.violation_value),
            first_violation_type=copied.first_violation_type,
            first_violation_value=float(copied.first_violation_value),
            violation_vector=deepcopy(copied.violation_vector) if isinstance(copied.violation_vector, dict) else copied.violation_vector,
            infeasibility_class=copied.infeasibility_class,
            infeasibility_severity=float(copied.infeasibility_severity),
            normalized_violation=float(copied.normalized_violation),
            taskset_upper_bound=copied.taskset_upper_bound,
            selected_reward=copied.selected_reward,
            selected_task_count=int(copied.selected_task_count),
            carrier_key=copied.carrier_key,
            fitness=float(copied.fitness),
        )

    def _update_timing_lp_stats_from_eval(self, evaluated: EvaluatedChromosome) -> None:
        decode_result = evaluated.decode_result if isinstance(evaluated.decode_result, dict) else {}
        timing_lp = decode_result.get("timing_lp") if isinstance(decode_result, dict) else None
        if not isinstance(timing_lp, dict):
            return
        total_warning_count = int(len(timing_lp.get("warnings") or []))
        numerical_warning_count = int(len(timing_lp.get("numerical_warnings") or []))
        serious_warning_count = int(len(timing_lp.get("serious_warnings") or []))
        if not bool(timing_lp.get("feasible", True)):
            self.timing_lp_infeasible_after_decoder_feasible_count += 1
            total_warning_count += 1
            serious_warning_count += 1
        self.timing_lp_warning_count += total_warning_count
        self.timing_lp_numerical_warning_count += numerical_warning_count
        self.timing_lp_serious_warning_count += serious_warning_count

    def _cache_timing_lp_eval(self, cache_key: Tuple[Any, ...], evaluated: EvaluatedChromosome) -> None:
        self._timing_lp_cache[cache_key] = deepcopy(evaluated)
        self._timing_lp_cache.move_to_end(cache_key)
        if self.timing_lp_cache_max_size is not None:
            while len(self._timing_lp_cache) > self.timing_lp_cache_max_size:
                self._timing_lp_cache.popitem(last=False)

    def _evaluate_formal(
        self,
        chrom: Chromosome,
        decode_res: Optional[Dict[str, Any]] = None,
        timing_mode: Optional[str] = None,
    ) -> EvaluatedChromosome:
        """
        Centralized formal evaluation entry for the main algorithm.
        Screening still uses earliest decode, but final objective evaluation follows
        self.evaluation_timing_mode and may use a phenotype-based LP cache.
        """
        ftm = getattr(self.initializer, "flight_time_matrix", None)
        mode = str(timing_mode or self.evaluation_timing_mode).strip().lower()
        if mode not in {"earliest", "lp"}:
            mode = "earliest"
        if decode_res is None:
            decode_res = self._decode_chromosome(chrom)
        if mode != "lp":
            return evaluate_chromosome(
                chrom,
                self.data,
                flight_time_matrix=ftm,
                H=self.H_val,
                decode_result=decode_res,
                timing_mode=mode,
                helper=self.helper,
                timing_lp_tol=self.timing_lp_tol,
            )

        self.timing_lp_calls += 1
        cache_key = self._build_timing_lp_cache_key(chrom, decode_res)
        if cache_key is not None and cache_key in self._timing_lp_cache:
            self.timing_lp_cache_hits += 1
            self._timing_lp_cache.move_to_end(cache_key)
            return self._clone_evaluated_for_chrom(self._timing_lp_cache[cache_key], chrom)

        self.timing_lp_cache_misses += 1
        t0 = time.perf_counter()
        evaluated = evaluate_chromosome(
            chrom,
            self.data,
            flight_time_matrix=ftm,
            H=self.H_val,
            decode_result=decode_res,
            timing_mode="lp",
            helper=self.helper,
            timing_lp_tol=self.timing_lp_tol,
        )
        self.timing_lp_total_time += max(0.0, time.perf_counter() - t0)
        self._update_timing_lp_stats_from_eval(evaluated)
        if cache_key is not None:
            self._cache_timing_lp_eval(cache_key, evaluated)
        return evaluated

    @staticmethod
    def _annotate_wrapper_origin(
        wrapper: Dict[str, Any],
        origin_route: Optional[str] = None,
        origin_generation: Optional[int] = None,
    ) -> Dict[str, Any]:
        if origin_route is not None:
            wrapper["origin_route"] = str(origin_route)
        if origin_generation is not None:
            wrapper["origin_generation"] = int(origin_generation)
        return wrapper

    def _evaluate_and_wrap(
        self,
        chrom: Chromosome,
        age: int = 0,
        origin_route: Optional[str] = None,
        origin_generation: Optional[int] = None,
    ) -> Dict[str, Any]:
        """封装评估逻辑：解码 + 适应度计算，支持自定义规划时间窗 H。"""
        decode_res = self._decode_chromosome(chrom)
        evaluated = self._evaluate_formal(chrom, decode_res=decode_res)
        wrapped = self._wrap_evaluated(evaluated, age=age)
        return self._annotate_wrapper_origin(wrapped, origin_route=origin_route, origin_generation=origin_generation)

    @staticmethod
    def _display_value_from_evaluated(evaluated: EvaluatedChromosome) -> float:
        """
        Backward-compatible scalar for logs/history only.
        Feasible incumbents expose primary objective directly so displayed best values
        stay aligned with the lexicographic evaluator.
        """
        if evaluated.feasible and evaluated.primary_obj is not None:
            return float(evaluated.primary_obj)
        return float(evaluated.fitness)

    def _evaluated_to_wrapper(self, evaluated: EvaluatedChromosome, age: int = 0) -> Dict[str, Any]:
        """Convert a structured evaluation into the population wrapper without side effects."""
        chrom = evaluated.chrom
        fit_val = evaluated.fitness
        feasible_flag = evaluated.feasible
        violation = evaluated.decode_result.get("violation")

        wrapped = {
            'chrom': chrom,
            'fitness': fit_val,
            'feasible': feasible_flag,
            'violation': violation,
            'primary_obj': evaluated.primary_obj,
            'secondary_obj': evaluated.secondary_obj,
            'rank_key': tuple(evaluated.rank_key),
            'decode_result': evaluated.decode_result,
            'violation_type': evaluated.violation_type,
            'violation_value': evaluated.violation_value,
            'first_violation_type': evaluated.first_violation_type,
            'first_violation_value': evaluated.first_violation_value,
            'violation_vector': dict(evaluated.violation_vector) if isinstance(evaluated.violation_vector, dict) else evaluated.violation_vector,
            'infeasibility_class': evaluated.infeasibility_class,
            'infeasibility_severity': evaluated.infeasibility_severity,
            'normalized_violation': evaluated.normalized_violation,
            'taskset_upper_bound': evaluated.taskset_upper_bound,
            'selected_reward': evaluated.selected_reward,
            'selected_task_count': evaluated.selected_task_count,
            'carrier_key': evaluated.carrier_key,
            'age': max(0, int(age)),
        }
        wrapped['virtual_fitness'] = self._compute_virtual_fitness(
            true_fitness=fit_val,
            feasible_flag=feasible_flag,
            violation=violation,
            age=wrapped['age'],
        )
        return wrapped

    def _wrap_evaluated(self, evaluated: EvaluatedChromosome, age: int = 0) -> Dict[str, Any]:
        feasible_primary = (
            float(evaluated.primary_obj)
            if evaluated.feasible and evaluated.primary_obj is not None
            else None
        )
        if feasible_primary is not None and feasible_primary > self.best_feasible:
            self.best_feasible = feasible_primary
            self.has_feasible = True
        return self._evaluated_to_wrapper(evaluated, age=age)

    def _wrapper_to_evaluated(self, indiv: Dict[str, Any]) -> EvaluatedChromosome:
        rank_key = indiv.get("rank_key")
        if rank_key is None:
            # Fallback for legacy wrapped entries without structured rank key.
            fit = float(indiv.get("fitness", -99999))
            if bool(indiv.get("feasible", False)):
                rank_key = (1.0, fit, 0.0, 0.0, 0.0, 0.0)
            else:
                v = float(max(0.0, indiv.get("violation_value", -fit)))
                rank_key = (0.0, -6.0, -v, 0.0, -v, 0.0)

        decode_result = indiv.get("decode_result")
        if not isinstance(decode_result, dict):
            decode_result = {"violation": indiv.get("violation")}

        return EvaluatedChromosome(
            chrom=indiv.get("chrom"),
            feasible=bool(indiv.get("feasible", False)),
            primary_obj=indiv.get("primary_obj"),
            secondary_obj=indiv.get("secondary_obj"),
            rank_key=tuple(rank_key),
            decode_result=decode_result,
            violation_type=indiv.get("violation_type"),
            violation_value=float(indiv.get("violation_value", 0.0)),
            first_violation_type=indiv.get("first_violation_type"),
            first_violation_value=float(indiv.get("first_violation_value", 0.0)),
            violation_vector=deepcopy(indiv.get("violation_vector")) if isinstance(indiv.get("violation_vector"), dict) else indiv.get("violation_vector"),
            infeasibility_class=indiv.get("infeasibility_class"),
            infeasibility_severity=float(indiv.get("infeasibility_severity", 0.0)),
            normalized_violation=float(indiv.get("normalized_violation", 0.0)),
            taskset_upper_bound=indiv.get("taskset_upper_bound"),
            selected_reward=indiv.get("selected_reward"),
            selected_task_count=int(indiv.get("selected_task_count", 0)),
            carrier_key=indiv.get("carrier_key"),
            fitness=float(indiv.get("fitness", -99999)),
        )

    def _wrapper_rank_key(self, indiv: Dict[str, Any]) -> Tuple[Any, ...]:
        return tuple(self._wrapper_to_evaluated(indiv).rank_key)

    def _quality_early_stop_min_gen(self) -> int:
        max_gens = max(1, int(self.params.get("max_gens", 1)))
        return max(
            int(self.quality_early_stop_min_gen_abs),
            int(math.ceil(float(self.quality_early_stop_min_gen_ratio) * float(max_gens))),
        )

    def _quality_early_stop_patience(self) -> int:
        if int(self.quality_early_stop_patience_abs) > 0:
            return int(self.quality_early_stop_patience_abs)
        max_gens = max(1, int(self.params.get("max_gens", 1)))
        return max(1, int(math.ceil(float(self.quality_early_stop_patience_ratio) * float(max_gens))))

    def _should_quality_early_stop(self, gen: int) -> bool:
        if not self.quality_early_stop_enabled:
            return False
        if not self.has_feasible:
            return False
        min_gen = self._quality_early_stop_min_gen()
        if int(gen) < int(min_gen):
            return False
        patience = self._quality_early_stop_patience()
        stagnation_gens = int(gen) - int(self.quality_early_stop_last_improve_gen)
        if stagnation_gens < int(patience):
            return False
        self.quality_early_stop_triggered = True
        self.quality_early_stop_gen = int(gen)
        self.quality_early_stop_reason = (
            f"no_lexicographic_improvement_for_{int(stagnation_gens)}_gens"
        )
        return True

    def _update_global_best_from_wrapper(self, indiv: Dict[str, Any]) -> bool:
        cand_eval = self._wrapper_to_evaluated(indiv)
        feasible_primary = (
            float(cand_eval.primary_obj)
            if cand_eval.feasible and cand_eval.primary_obj is not None
            else None
        )
        if feasible_primary is not None and feasible_primary > float(self.best_feasible):
            self.best_feasible = feasible_primary
            self.has_feasible = True
        if self.best_evaluated is None or dominates(cand_eval, self.best_evaluated):
            self.best_evaluated = cand_eval
            self.best_fitness = self._display_value_from_evaluated(cand_eval)
            self.best_individual = deepcopy(indiv.get("chrom"))
            return True
        return False

    def _bump_exact_rejection_reason(self, reason: str) -> None:
        self.exact_candidate_rejection_reasons[reason] = (
            int(self.exact_candidate_rejection_reasons.get(reason, 0)) + 1
        )

    @staticmethod
    def _classify_exact_candidate_rejection(
        candidate_eval: EvaluatedChromosome,
        current_eval: EvaluatedChromosome,
    ) -> str:
        if tuple(candidate_eval.rank_key) == tuple(current_eval.rank_key):
            return "equal_rank_no_dominance"
        if candidate_eval.feasible and not current_eval.feasible:
            return "unexpected_feasible_not_dominating_infeasible"
        if (not candidate_eval.feasible) and current_eval.feasible:
            return "candidate_infeasible_vs_current_feasible"
        if candidate_eval.feasible and current_eval.feasible:
            cand_p = float(candidate_eval.primary_obj) if candidate_eval.primary_obj is not None else float("-inf")
            curr_p = float(current_eval.primary_obj) if current_eval.primary_obj is not None else float("-inf")
            if cand_p < curr_p:
                return "feasible_lower_primary_obj"
            cand_s = float(candidate_eval.secondary_obj) if candidate_eval.secondary_obj is not None else float("inf")
            curr_s = float(current_eval.secondary_obj) if current_eval.secondary_obj is not None else float("inf")
            if cand_s > curr_s:
                return "feasible_worse_secondary_obj"
            return "feasible_non_dominating"
        if float(candidate_eval.violation_value) > float(current_eval.violation_value):
            return "infeasible_worse_violation"
        return "infeasible_non_dominating"

    def build_run_summary(self, runtime_sec: Optional[float] = None) -> Dict[str, Any]:
        """
        Build a stable run summary payload for experiment runners and artifacts.
        This keeps timing-LP statistics centralized instead of reassembling them
        in multiple scripts.
        """
        timing_lp_avg = (
            self.timing_lp_total_time / self.timing_lp_cache_misses
            if self.timing_lp_cache_misses > 0
            else 0.0
        )
        timing_lp_hit_rate = (
            float(self.timing_lp_cache_hits) / float(self.timing_lp_calls)
            if self.timing_lp_calls > 0
            else 0.0
        )
        best_primary_obj = None
        best_secondary_obj = None
        if self.best_evaluated is not None:
            best_primary_obj = self.best_evaluated.primary_obj
            best_secondary_obj = self.best_evaluated.secondary_obj
        quality_early_stop_min_gen = self._quality_early_stop_min_gen()
        quality_early_stop_patience = self._quality_early_stop_patience()
        enable_local_search = bool(self.ls_enable_p or self.ls_enable_a)
        local_search_calls_total = int(self.p_ls_calls + self.a_ls_calls)
        local_search_warnings: List[str] = []
        if enable_local_search and local_search_calls_total <= 0:
            local_search_warnings.append("local_search_enabled_but_not_called")
        module_flags = self._module_flags()
        local_search_moves_attempted = int(self.sequencing_moves_attempted + self.assignment_moves_attempted)

        summary = {
            "method": self.method,
            "algorithm_name": self.algorithm_name,
            "ablation_mode": self.ablation_mode,
            "ablation_label": self.ablation_label,
            "module_flags": dict(module_flags),
            "basic_ma_mode": bool(self.basic_ma_mode),
            "init_mode": self.init_mode,
            "evaluation_timing_mode": self.evaluation_timing_mode,
            "screening_timing_mode": self.screening_timing_mode,
            "use_timing_lp_cache": bool(self.use_timing_lp_cache),
            "fixed_t_refinement_preserves_T": True,
            "t_perturb_in_ap_refinement": False,
            "fixed_t_children_generated": int(self.fixed_t_children_generated),
            "fixed_t_children_changed_T_count": int(self.fixed_t_children_changed_T_count),
            "t_move_recombine_count": int(self.t_move_recombine_count),
            "t_move_local_count": int(self.t_move_local_count),
            "t_move_ruin_recreate_count": int(self.t_move_ruin_recreate_count),
            "t_move_local_add_count": int(self.t_move_local_add_count),
            "t_move_local_drop_count": int(self.t_move_local_drop_count),
            "t_move_local_swap_count": int(self.t_move_local_swap_count),
            "t_maturation_enabled": bool(self.t_maturation_enabled),
            "t_maturation_mode": str(self.t_maturation_mode),
            "t_maturation_variants_full": int(self.t_maturation_variants_full),
            "t_maturation_variants_conditional": int(self.t_maturation_variants_conditional),
            "t_maturation_variants_ruin": int(self.t_maturation_variants_ruin),
            "t_maturation_lp_top_q": int(self.t_maturation_lp_top_q),
            "t_maturation_hamming_threshold": int(self.t_maturation_hamming_threshold),
            "t_maturation_only_for_novel_T": bool(self.t_maturation_only_for_novel_T),
            "t_maturation_calls": int(self.t_maturation_calls),
            "t_maturation_variants_built": int(self.t_maturation_variants_built),
            "t_maturation_variants_evaluated": int(self.t_maturation_variants_evaluated),
            "t_maturation_best_not_first_count": int(self.t_maturation_best_not_first_count),
            "t_maturation_conditional_triggered_count": int(self.t_maturation_conditional_triggered_count),
            "t_maturation_skipped_existing_T_count": int(self.t_maturation_skipped_existing_T_count),
            "t_maturation_skipped_low_hamming_count": int(self.t_maturation_skipped_low_hamming_count),
            "t_maturation_lp_saved_estimate": int(self.t_maturation_lp_saved_estimate),
            "timing_lp_calls": int(self.timing_lp_calls),
            "timing_lp_cache_hits": int(self.timing_lp_cache_hits),
            "timing_lp_cache_misses": int(self.timing_lp_cache_misses),
            "timing_lp_cache_hit_rate": float(timing_lp_hit_rate),
            "timing_lp_total_time": float(self.timing_lp_total_time),
            "timing_lp_avg_time": float(timing_lp_avg),
            "timing_lp_warning_count": int(self.timing_lp_warning_count),
            "timing_lp_numerical_warning_count": int(self.timing_lp_numerical_warning_count),
            "timing_lp_serious_warning_count": int(self.timing_lp_serious_warning_count),
            "timing_lp_infeasible_after_decoder_feasible_count": int(
                self.timing_lp_infeasible_after_decoder_feasible_count
            ),
            "enable_local_search": bool(enable_local_search),
            "enable_p_local_search": bool(self.ls_enable_p),
            "enable_a_local_search": bool(self.ls_enable_a),
            "enable_relay_consolidation": bool(self.ls_enable_relay),
            "ls_enable_p": bool(self.ls_enable_p),
            "ls_enable_a": bool(self.ls_enable_a),
            "ls_enable_relay": bool(self.ls_enable_relay),
            "neutral_filter_enabled": bool(self.neutral_filter_enabled),
            "fixed_t_refinement_enabled": bool(self.fixed_t_refinement_enabled),
            "restricted_milp_enabled": bool(self.restricted_milp_enabled),
            "decoder_calls": int(self.decoder_calls),
            "feasible_decode_calls": int(self.feasible_decode_calls),
            "infeasible_decode_calls": int(self.infeasible_decode_calls),
            "local_search_every": int(self.local_search_every),
            "local_search_calls_total": int(local_search_calls_total),
            "local_search_moves_attempted": int(local_search_moves_attempted),
            "local_search_moves_accepted": int(self.local_search_moves_accepted),
            "sequencing_moves_attempted": int(self.sequencing_moves_attempted),
            "assignment_moves_attempted": int(self.assignment_moves_attempted),
            "local_search_runtime_sec": float(self.local_search_runtime_sec),
            "generation_count": int(self.generation_count),
            "local_search_improvement_total": int(self.p_ls_improvement_count + self.a_ls_improvement_count),
            "local_search_improvement_rate": float(
                (self.p_ls_improvement_count + self.a_ls_improvement_count) / local_search_calls_total
            )
            if local_search_calls_total > 0
            else 0.0,
            "p_ls_calls": int(self.p_ls_calls),
            "p_ls_improvement_count": int(self.p_ls_improvement_count),
            "p_ls_improvement_rate": float(self.p_ls_improvement_count / self.p_ls_calls)
            if self.p_ls_calls > 0
            else 0.0,
            "p_ls_neutral_skipped_count": int(self.p_ls_neutral_skipped_count),
            "neutral_move_skips_total": int(self.ls_neutral_skips),
            "p_ls_neutral_skipped_avg_per_call": float(self.p_ls_neutral_skipped_count / self.p_ls_calls)
            if self.p_ls_calls > 0
            else 0.0,
            "a_ls_calls": int(self.a_ls_calls),
            "a_ls_improvement_count": int(self.a_ls_improvement_count),
            "a_ls_improvement_rate": float(self.a_ls_improvement_count / self.a_ls_calls)
            if self.a_ls_calls > 0
            else 0.0,
            "relay_consolidation_calls": int(self.relay_consolidation_calls),
            "relay_consolidation_improvement_count": int(self.relay_consolidation_improvement_count),
            "relay_consolidation_improvement_rate": float(
                self.relay_consolidation_improvement_count / self.relay_consolidation_calls
            )
            if self.relay_consolidation_calls > 0
            else 0.0,
            "local_search_warnings": list(local_search_warnings),
            "best_primary_obj": best_primary_obj,
            "best_secondary_obj": best_secondary_obj,
            "best_fitness": float(self.best_fitness),
            "best_feasible": float(self.best_feasible) if self.has_feasible else None,
            "runtime_sec": float(runtime_sec) if runtime_sec is not None else None,
            "quality_early_stop_enabled": bool(self.quality_early_stop_enabled),
            "quality_early_stop_min_gen": int(quality_early_stop_min_gen),
            "quality_early_stop_patience": int(quality_early_stop_patience),
            "quality_early_stop_last_improve_gen": int(self.quality_early_stop_last_improve_gen),
            "quality_early_stop_triggered": bool(self.quality_early_stop_triggered),
            "quality_early_stop_gen": self.quality_early_stop_gen,
            "quality_early_stop_reason": str(self.quality_early_stop_reason),
            "exact_calls": int(self.exact_calls),
            "exact_crossgen_dedup_enabled": bool(self.exact_crossgen_dedup_enabled),
            "exact_seen_T_size": int(len(self.exact_seen_t_signatures)),
            "exact_skipped_seen_T_count": int(self.exact_skipped_seen_T_count),
            "exact_selection_mode": str(self.exact_selection_mode),
            "exact_max_candidates_per_call": int(self.exact_max_candidates_per_call),
            "exact_diverse_t_min_bucket_size": int(self.exact_diverse_t_min_bucket_size),
            "exact_diverse_t_rank_by": str(self.exact_diverse_t_rank_by),
            "exact_success_count": int(self.exact_success_count),
            "exact_improvements": int(self.exact_improvements),
            "exact_candidate_generated_count": int(self.exact_candidate_generated_count),
            "exact_candidate_accepted_count": int(self.exact_candidate_accepted_count),
            "exact_candidate_rejected_count": int(self.exact_candidate_rejected_count),
            "exact_distinct_T_candidates_count": int(self.exact_distinct_T_candidates_count),
            "exact_repeated_T_candidates_count": int(self.exact_repeated_T_candidates_count),
            "exact_candidate_rejection_reasons": dict(self.exact_candidate_rejection_reasons),
            "exact_candidate_eval_timing_mode": dict(self.exact_candidate_eval_timing_modes),
            "exact_last_candidate_summary": dict(self.exact_last_candidate_summary),
            "exact_status_counts": dict(self.exact_status_counts),
            "exact_improvement_counts": dict(self.exact_improvement_counts),
            "exact_time_total_sec": float(self.exact_time_total_sec),
            "exact_time_by_status": dict(self.exact_time_by_status),
        }
        if self.deprecated_config_warnings:
            summary["deprecated_config_warnings"] = list(self.deprecated_config_warnings)
        if self.t_diversity_tracker is not None:
            summary.update(self.t_diversity_tracker.build_compact_summary())
        if self.t_diversity_artifacts:
            summary["t_diversity_artifacts"] = dict(self.t_diversity_artifacts)
        if self.t_route_contribution_artifacts:
            summary["t_route_contribution_artifacts"] = dict(self.t_route_contribution_artifacts)
        return summary

    def _load_exact_fixed_t_model_class(self):
        """
        Lazy-load exact model class to avoid hard dependency during normal heuristic runs.
        """
        try:
            from ..solver.version3 import FUAV_OPCT_MILP_Model  # type: ignore
            return FUAV_OPCT_MILP_Model
        except Exception:
            try:
                from src.solver.version3 import FUAV_OPCT_MILP_Model  # type: ignore
                return FUAV_OPCT_MILP_Model
            except Exception:
                from solver.version3 import FUAV_OPCT_MILP_Model  # type: ignore
                return FUAV_OPCT_MILP_Model

    def _load_exact_reconstruction_builder(self):
        """
        Lazy-load exact reconstruction helper to keep this path detached and optional.
        """
        try:
            from .exact_reconstruction import reconstruct_chromosome_from_exact_result  # type: ignore
            return reconstruct_chromosome_from_exact_result
        except Exception:
            try:
                from src.algorithm.exact_reconstruction import reconstruct_chromosome_from_exact_result  # type: ignore
                return reconstruct_chromosome_from_exact_result
            except Exception:
                from exact_reconstruction import reconstruct_chromosome_from_exact_result  # type: ignore
                return reconstruct_chromosome_from_exact_result

    def _extract_T_for_fixed_t_exact(self, chrom_or_wrapper: Any) -> List[int]:
        """
        Accept either a chromosome tuple (T, A, P) or a wrapper dict {'chrom': ...},
        and return a validated binary task-selection vector T.
        """
        chrom = chrom_or_wrapper
        if isinstance(chrom_or_wrapper, dict):
            chrom = chrom_or_wrapper.get("chrom")
        if not isinstance(chrom, tuple) or len(chrom) != 3:
            raise ValueError("Expected chromosome tuple (T, A, P) or wrapper with key 'chrom'.")
        T = list(chrom[0])
        expected_len = len(self.data.get("target_rewards", []))
        if len(T) != expected_len:
            raise ValueError(f"T length mismatch: expected {expected_len}, got {len(T)}.")
        normalized = []
        for idx, val in enumerate(T):
            ival = int(val)
            if ival not in (0, 1):
                raise ValueError(f"T[{idx}] must be 0/1, got {val}.")
            normalized.append(ival)
        return normalized

    def solve_fixed_t_exact_bridge(
        self,
        chrom_or_wrapper: Any,
        time_limit_stage1: float = 60.0,
        time_limit_stage2: float = 60.0,
        quiet: bool = True,
        exact: bool = True,
        mipgap: float = 0.0,
        lex_fix_tol: float = 1e-6,
        exact_gap_tol: float = 1e-9,
    ) -> Dict[str, Any]:
        """
        Thin bridge test path:
        - extract T from chromosome/wrapper
        - call exact fixed-T lexicographic MILP solver
        - return a compact result dict
        This helper is intentionally detached from the main evolutionary loop.
        """
        T = self._extract_T_for_fixed_t_exact(chrom_or_wrapper)
        model_cls = self._load_exact_fixed_t_model_class()
        exact_model = model_cls(self.data, H=self.H_val)
        exact_model.build_model()
        raw = exact_model.solve_fixed_T_lexicographic(
            T,
            time_limit_stage1=float(time_limit_stage1),
            time_limit_stage2=float(time_limit_stage2),
            quiet=bool(quiet),
            exact=bool(exact),
            mipgap=float(mipgap),
            lex_fix_tol=float(lex_fix_tol),
            exact_gap_tol=float(exact_gap_tol),
        )
        stage2_applied = bool(raw.get("stage2_applied", False))
        secondary_obj = raw.get("secondary_objective") if stage2_applied else None
        return {
            "T": T,
            "status": raw.get("status"),
            "status_code": raw.get("status_code"),
            "status_string": raw.get("status_string"),
            "primary_objective": raw.get("primary_objective"),
            "secondary_objective": secondary_obj,
            "stage2_applied": stage2_applied,
            "nonzero_values": raw.get("nonzero_values", {}),
            "raw_result": raw,
        }

    def _normalize_fixed_t_exact_result(
        self,
        bridge_result: Optional[Dict[str, Any]],
        elapsed_time_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Normalize raw fixed-T bridge output into a stable heuristic-side record.
        This helper is defensive and never raises on missing optional fields.
        """
        raw_bridge = bridge_result if isinstance(bridge_result, dict) else {}

        status = raw_bridge.get("status")
        status_code = raw_bridge.get("status_code")
        status_string = raw_bridge.get("status_string")
        stage2_applied = bool(raw_bridge.get("stage2_applied", False))

        def _to_finite_number(value: Any) -> Optional[float]:
            if isinstance(value, bool):
                return None
            if isinstance(value, (int, float)):
                fval = float(value)
                if math.isfinite(fval):
                    return fval
            return None

        primary_num = _to_finite_number(raw_bridge.get("primary_objective"))
        secondary_num = _to_finite_number(raw_bridge.get("secondary_objective")) if stage2_applied else None

        nonzero_values = raw_bridge.get("nonzero_values")
        if not isinstance(nonzero_values, dict):
            nonzero_values = {}

        error_flag = False
        error_code: Any = None
        status_norm = str(status).strip().lower() if status is not None else ""
        if status_norm in {"cplex_error", "error", "failed", "failure"}:
            error_flag = True

        status_string_text = str(status_string) if status_string is not None else ""
        match = re.search(r"error\s+(\d+)", status_string_text, flags=re.IGNORECASE)
        if match:
            try:
                error_code = int(match.group(1))
            except Exception:
                error_code = match.group(1)

        raw_exact = raw_bridge.get("raw_result")
        if error_code is None and isinstance(raw_exact, dict):
            nested_code = raw_exact.get("status_code")
            if nested_code is not None:
                error_code = nested_code

        usable_primary = primary_num is not None
        if (not error_flag) and stage2_applied and usable_primary:
            exact_available = True
            exact_status_class = "stage2_exact"
        elif (not error_flag) and (not stage2_applied) and usable_primary:
            exact_available = True
            exact_status_class = "stage1_only"
        else:
            exact_available = False
            exact_status_class = "unavailable"

        elapsed_source = elapsed_time_sec if elapsed_time_sec is not None else raw_bridge.get("elapsed_time_sec")
        elapsed_norm = _to_finite_number(elapsed_source)

        normalized = {
            "exact_available": exact_available,
            "exact_status_class": exact_status_class,
            "T": raw_bridge.get("T"),
            "primary_objective": primary_num if exact_available else None,
            "secondary_objective": secondary_num if exact_status_class == "stage2_exact" else None,
            "stage2_applied": bool(stage2_applied and exact_status_class == "stage2_exact"),
            "nonzero_values": nonzero_values if exact_available else {},
            "elapsed_time_sec": elapsed_norm,
            "status": status,
            "status_code": status_code,
            "status_string": status_string,
            "error_flag": bool(error_flag or exact_status_class == "unavailable"),
            "error_code": error_code,
            "raw_result": raw_bridge,
        }
        return normalized

    def solve_fixed_t_exact_bridge_normalized(
        self,
        chrom_or_wrapper: Any,
        time_limit_stage1: float = 60.0,
        time_limit_stage2: float = 60.0,
        quiet: bool = True,
        exact: bool = True,
        mipgap: float = 0.0,
        lex_fix_tol: float = 1e-6,
        exact_gap_tol: float = 1e-9,
    ) -> Dict[str, Any]:
        """
        Tiny convenience wrapper: raw bridge call + normalized record.
        Detached from the main evolutionary loop.
        """
        t0 = time.perf_counter()
        raw_bridge = self.solve_fixed_t_exact_bridge(
            chrom_or_wrapper,
            time_limit_stage1=time_limit_stage1,
            time_limit_stage2=time_limit_stage2,
            quiet=quiet,
            exact=exact,
            mipgap=mipgap,
            lex_fix_tol=lex_fix_tol,
            exact_gap_tol=exact_gap_tol,
        )
        elapsed = time.perf_counter() - t0
        return self._normalize_fixed_t_exact_result(raw_bridge, elapsed_time_sec=elapsed)

    def build_fixed_t_exact_candidate(
        self,
        chrom_or_wrapper: Any,
        time_limit_stage1: float = 60.0,
        time_limit_stage2: float = 60.0,
        quiet: bool = True,
        exact: bool = True,
        mipgap: float = 0.0,
        lex_fix_tol: float = 1e-6,
        exact_gap_tol: float = 1e-9,
        threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Thin bridge candidate helper (detached from run loop):
        1) call normalized fixed-T exact bridge
        2) reconstruct TAP when exact result is available
        3) evaluate reconstructed TAP with heuristic evaluation path
        4) return a compact candidate record
        """
        normalized_result = self.solve_fixed_t_exact_bridge_normalized(
            chrom_or_wrapper,
            time_limit_stage1=time_limit_stage1,
            time_limit_stage2=time_limit_stage2,
            quiet=quiet,
            exact=exact,
            mipgap=mipgap,
            lex_fix_tol=lex_fix_tol,
            exact_gap_tol=exact_gap_tol,
        )

        record: Dict[str, Any] = {
            "candidate_available": False,
            "exact_status_class": normalized_result.get("exact_status_class"),
            "reconstructed_chrom": None,
            "candidate_wrapper": None,
            "candidate_evaluated": None,
            "exact_meta": normalized_result,
            "reconstruction_meta": None,
        }

        if not bool(normalized_result.get("exact_available", False)):
            record["unavailable_reason"] = (
                "Normalized exact result unavailable; skip TAP reconstruction and candidate evaluation."
            )
            return record

        input_T = self._extract_T_for_fixed_t_exact(chrom_or_wrapper)
        reconstruct_fn = self._load_exact_reconstruction_builder()
        reconstruction = reconstruct_fn(
            input_T,
            normalized_result,
            self.helper,
            self.data,
            threshold=float(threshold),
        )

        reconstructed_chrom: Chromosome = (
            list(reconstruction["T"]),
            list(reconstruction["A"]),
            list(reconstruction["P"]),
        )
        decode_res = self._decode_chromosome(reconstructed_chrom)
        evaluated = self._evaluate_formal(reconstructed_chrom, decode_res=decode_res)
        exact_primary = normalized_result.get("primary_objective")
        exact_secondary = normalized_result.get("secondary_objective")
        delta_primary = None
        delta_secondary = None
        if isinstance(exact_primary, (int, float)) and evaluated.primary_obj is not None:
            delta_primary = float(evaluated.primary_obj) - float(exact_primary)
        if isinstance(exact_secondary, (int, float)) and evaluated.secondary_obj is not None:
            delta_secondary = float(evaluated.secondary_obj) - float(exact_secondary)

        candidate_wrapper = self._evaluated_to_wrapper(evaluated, age=0)
        candidate_wrapper["timing_mode"] = self.evaluation_timing_mode
        candidate_wrapper["exact_primary_objective"] = exact_primary
        candidate_wrapper["exact_secondary_objective"] = exact_secondary
        candidate_wrapper["exact_evaluator_primary_delta"] = delta_primary
        candidate_wrapper["exact_evaluator_secondary_delta"] = delta_secondary

        record["candidate_available"] = True
        record["reconstructed_chrom"] = reconstructed_chrom
        record["candidate_wrapper"] = candidate_wrapper
        record["candidate_evaluated"] = evaluated
        record["reconstruction_meta"] = reconstruction
        record["evaluation_meta"] = {
            "timing_mode": self.evaluation_timing_mode,
            "exact_primary_objective": exact_primary,
            "exact_secondary_objective": exact_secondary,
            "heuristic_primary_obj": evaluated.primary_obj,
            "heuristic_secondary_obj": evaluated.secondary_obj,
            "delta_primary_vs_exact": delta_primary,
            "delta_secondary_vs_exact": delta_secondary,
        }
        return record

    @staticmethod
    def log_fixed_t_exact_bridge_result(result: Dict[str, Any], prefix: str = "[Fixed-T Exact]") -> None:
        """
        Tiny debug logger for bridge probing; does not affect algorithm flow.
        """
        print(
            f"{prefix} status={result.get('status')} "
            f"primary={result.get('primary_objective')} "
            f"secondary={result.get('secondary_objective')} "
            f"stage2_applied={result.get('stage2_applied')}"
        )

    def _apply_local_search_on_elites(self, gen: Optional[int] = None):
        """
        在当前种群上执行“按概率抽样”的局部搜索：
        - 精英个体被抽中的概率更高
        - 非精英也保留一定概率，避免失去进化动力
        - 每代搜索预算仍由 ls_top_k / ls_ratio 控制
        """
        ls_t0 = time.perf_counter()

        def _finish(value=0.0):
            self.local_search_runtime_sec += max(0.0, time.perf_counter() - ls_t0)
            return value

        n = len(self.population)
        self.ls_sampled_feasible = 0
        self.ls_sampled_infeasible = 0
        if n == 0:
            return _finish(0.0)
        budget = self.ls_top_k if self.ls_top_k and self.ls_top_k > 0 else 0
        if budget == 0 and self.ls_ratio > 0:
            budget = max(1, int(n * self.ls_ratio))
        if budget <= 0:
            return _finish(0.0)
        budget = min(budget, n)

        # 基于 rank_key 排名构造抽样权重
        order = sorted(
            range(n),
            key=lambda idx: self._wrapper_rank_key(self.population[idx]),
            reverse=True,
        )
        rank_pos = {idx: pos for pos, idx in enumerate(order)}
        weights = []
        for idx, indiv in enumerate(self.population):
            pos = rank_pos[idx]
            rank_score = 1.0 if n == 1 else (1.0 - pos / (n - 1))
            p_sel = self.ls_prob_worst + (self.ls_prob_best - self.ls_prob_worst) * (rank_score ** self.ls_prob_power)
            if not indiv.get('feasible', False):
                p_sel = min(1.0, p_sel + self.ls_prob_infeasible_boost)
            weights.append(max(1e-9, p_sel))

        # 无放回抽样，保持预算规模稳定
        selected_indices = []
        working_weights = weights[:]
        for _ in range(budget):
            total_w = sum(working_weights)
            if total_w <= 0:
                break
            idx = random.choices(range(n), weights=working_weights, k=1)[0]
            selected_indices.append(idx)
            working_weights[idx] = 0.0
        selected_indices.sort()
        self.ls_sampled_feasible = sum(
            1 for i in selected_indices if self.population[i].get('feasible', False)
        )
        self.ls_sampled_infeasible = len(selected_indices) - self.ls_sampled_feasible

        updated = False
        improvements = []
        ftm = getattr(self.initializer, 'flight_time_matrix', None)
        H_val = self.H_val

        for i in selected_indices:
            indiv = self.population[i]
            before_fit = indiv['fitness']
            a_improved = False
            if self.ls_enable_a:
                self.a_ls_calls += 1
                a_pick = random.random()
                use_injection = a_pick < self.a_ls_inject_prob
                if self.ls_enable_relay:
                    bundle_threshold = self.a_ls_inject_prob + (1.0 - self.a_ls_inject_prob) * 0.5
                    use_bundle = (not use_injection) and (a_pick < bundle_threshold)
                    use_relay = (not use_injection) and (not use_bundle)
                else:
                    use_bundle = not use_injection
                    use_relay = False

                if use_injection:
                    if self.t_route_tracker is not None:
                        self.t_route_tracker.record_attempt("local_search_A")
                    before_attempts = int(self.a_ls_attempts)
                    a_improved = self._apply_A_injection_local_search(indiv, ftm, gen=gen)
                    self.assignment_moves_attempted += max(0, int(self.a_ls_attempts) - before_attempts)
                elif use_bundle:
                    if self.t_route_tracker is not None:
                        self.t_route_tracker.record_attempt("local_search_A")
                    a_stats: Dict[str, int] = {}
                    a_eval = used_uav_bundle_swap(
                        indiv['chrom'],
                        self.data,
                        self.helper,
                        ftm,
                        H=H_val,
                        ta_ub_fn=self._get_upper_bound_ta,
                        lb_infeasible_fn=self._fast_infeasible_lb_ta,
                        prescreen_stats=a_stats,
                        evaluator=self._evaluate_formal,
                    )
                    self.assignment_moves_attempted += int(a_stats.get("attempts", 0))
                    current_eval = self._wrapper_to_evaluated(indiv)
                    # Use lexicographic dominance for LS acceptance.
                    if dominates(a_eval, current_eval):
                        updated_indiv = self._wrap_evaluated(a_eval, age=indiv.get("age", 0))
                        self._annotate_wrapper_origin(updated_indiv, "local_search_A", gen)
                        if self.t_route_tracker is not None:
                            self.t_route_tracker.record_generated("local_search_A", updated_indiv)
                        indiv.update(updated_indiv)
                        a_improved = True
                elif use_relay:
                    self.relay_consolidation_calls += 1
                    if self.t_route_tracker is not None:
                        self.t_route_tracker.record_attempt("local_search_A")
                    a_stats = {}
                    a_eval = relay_pattern_consolidation(
                        indiv['chrom'],
                        self.data,
                        self.helper,
                        ftm,
                        H=H_val,
                        ta_ub_fn=self._get_upper_bound_ta,
                        lb_infeasible_fn=self._fast_infeasible_lb_ta,
                        prescreen_stats=a_stats,
                        evaluator=self._evaluate_formal,
                    )
                    self.assignment_moves_attempted += int(a_stats.get("attempts", 0))

                    current_eval = self._wrapper_to_evaluated(indiv)
                    # Use lexicographic dominance for LS acceptance.
                    if dominates(a_eval, current_eval):
                        updated_indiv = self._wrap_evaluated(a_eval, age=indiv.get("age", 0))
                        self._annotate_wrapper_origin(updated_indiv, "local_search_A", gen)
                        if self.t_route_tracker is not None:
                            self.t_route_tracker.record_generated("local_search_A", updated_indiv)
                        indiv.update(updated_indiv)
                        a_improved = True
                        self.relay_consolidation_improvement_count += 1
            if a_improved:
                self.a_ls_improvement_count += 1
                self.local_search_moves_accepted += 1
                updated = True
            if self.ls_enable_p:
                ls_stats = {}
                if self.t_route_tracker is not None:
                    self.t_route_tracker.record_attempt("local_search_P")
                ls_eval = local_search_P(
                    indiv['chrom'],
                    self.data,
                    self.helper,
                    ftm,
                    H=H_val,
                    stats=ls_stats,
                    evaluator=self._evaluate_formal,
                    neutral_filter_enabled=self.neutral_filter_enabled,
                )
                self.ls_calls += 1
                self.p_ls_calls += 1
                neutral_skips = int(ls_stats.get("neutral_skips", 0))
                self.ls_neutral_skips += neutral_skips
                self.p_ls_neutral_skipped_count += neutral_skips
                self.sequencing_moves_attempted += int(ls_stats.get("sequencing_moves_attempted", 0))
                current_eval = self._wrapper_to_evaluated(indiv)
                # Use lexicographic dominance for LS acceptance.
                if dominates(ls_eval, current_eval):
                    updated_indiv = self._wrap_evaluated(ls_eval, age=indiv.get("age", 0))
                    self._annotate_wrapper_origin(updated_indiv, "local_search_P", gen)
                    if self.t_route_tracker is not None:
                        self.t_route_tracker.record_generated("local_search_P", updated_indiv)
                    indiv.update(updated_indiv)
                    updated = True
                    self.p_ls_improvement_count += 1
                    self.local_search_moves_accepted += max(1, int(ls_stats.get("moves_accepted", 0)))
            after_fit = indiv['fitness']
            if before_fit != 0:
                improvements.append((after_fit - before_fit) / abs(before_fit))
            else:
                improvements.append(0.0)

        if updated:
            # 重新排序并更新全局最优
            # Sort by lexicographic rank key.
            self.population.sort(key=self._wrapper_rank_key, reverse=True)
            # Use lexicographic dominance for incumbent update.
            self._update_global_best_from_wrapper(self.population[0])
        self._refresh_population_virtual()
        if not improvements:
            return _finish(0.0)
        return _finish(sum(improvements) / len(improvements))

    def _chrom_to_key(self, chrom: Chromosome):
        def _to_tuple(obj):
            if isinstance(obj, (list, tuple)):
                return tuple(_to_tuple(v) for v in obj)
            tolist = getattr(obj, "tolist", None)
            if callable(tolist):
                return _to_tuple(tolist())
            return obj
        return _to_tuple(chrom)

    def _population_stats(self):
        if not self.population:
            return 0.0, 0.0, 0, 0
        fits = [indiv['fitness'] for indiv in self.population]
        mean = sum(fits) / len(fits)
        var = sum((f - mean) ** 2 for f in fits) / len(fits)
        std = math.sqrt(var)
        unique_chrom = len({self._chrom_to_key(ind['chrom']) for ind in self.population})
        unique_t = len({tuple(ind['chrom'][0]) for ind in self.population})
        return mean, std, unique_chrom, unique_t

    def _select_elites_with_t_cap(self, ranked_population: List[Dict[str, Any]], target_size: int) -> List[Dict[str, Any]]:
        """
        Greedily select top-ranked elites while limiting repeated identical-T survivors.
        Disabled by default when t_bucket_survivor_cap_ratio >= 1.0.
        """
        target_size = max(0, int(target_size))
        if target_size == 0:
            return []
        if self.t_bucket_survivor_cap_ratio >= 1.0:
            return ranked_population[:target_size]

        per_t_cap = max(1, int(math.ceil(target_size * self.t_bucket_survivor_cap_ratio)))
        selected: List[Dict[str, Any]] = []
        t_counts: Counter = Counter()
        skipped: List[Dict[str, Any]] = []

        for indiv in ranked_population:
            if len(selected) >= target_size:
                break
            t_key = tuple(indiv['chrom'][0])
            if t_counts[t_key] < per_t_cap:
                selected.append(indiv)
                t_counts[t_key] += 1
            else:
                skipped.append(indiv)

        if len(selected) < target_size and skipped:
            for indiv in skipped:
                if len(selected) >= target_size:
                    break
                selected.append(indiv)

        return selected[:target_size]

    def _select_exact_candidate_indices(self, max_candidates: int) -> List[int]:
        """Select exact-intensification candidates from current population."""
        max_candidates = max(0, int(max_candidates))
        if max_candidates <= 0:
            return []
        feasible_items: List[Tuple[int, Dict[str, Any]]] = [
            (idx, indiv)
            for idx, indiv in enumerate(self.population)
            if bool(indiv.get("feasible", False))
        ]
        if not feasible_items:
            return []
        selected_indices: List[int] = []
        selected_t_signatures = set()

        def _t_signature(indiv: Dict[str, Any]) -> int:
            signature = 0
            for val in indiv["chrom"][0]:
                signature = (signature << 1) | (1 if int(val) != 0 else 0)
            return signature

        def _consider_items(items: List[Tuple[int, Dict[str, Any]]]) -> None:
            for idx, indiv in items:
                if len(selected_indices) >= max_candidates:
                    break
                t_sig = _t_signature(indiv)
                if self.exact_crossgen_dedup_enabled and t_sig in self.exact_seen_t_signatures:
                    self.exact_skipped_seen_T_count += 1
                    continue
                if t_sig in selected_t_signatures:
                    continue
                selected_t_signatures.add(t_sig)
                selected_indices.append(idx)

        if self.exact_selection_mode != "diverse_T":
            _consider_items(feasible_items)
            return selected_indices[:max_candidates]

        buckets: Dict[Tuple[int, ...], List[Tuple[int, Dict[str, Any]]]] = {}
        for idx, indiv in feasible_items:
            t_key = tuple(int(v) for v in indiv["chrom"][0])
            buckets.setdefault(t_key, []).append((idx, indiv))

        representatives: List[Tuple[int, Dict[str, Any]]] = []
        for bucket_items in buckets.values():
            if len(bucket_items) < self.exact_diverse_t_min_bucket_size:
                continue
            if self.exact_diverse_t_rank_by == "best_rank_in_bucket":
                best_item = max(bucket_items, key=lambda item: self._wrapper_rank_key(item[1]))
            else:
                best_item = max(bucket_items, key=lambda item: self._wrapper_rank_key(item[1]))
            representatives.append(best_item)

        representatives.sort(key=lambda item: self._wrapper_rank_key(item[1]), reverse=True)
        _consider_items(representatives)
        if len(selected_indices) < max_candidates:
            _consider_items(feasible_items)
        return selected_indices[:max_candidates]

    def _compute_t_diversity_stats(self, gen: int) -> Dict[str, float]:
        if self.t_diversity_tracker is None:
            self.t_diversity_tracker = TLayerDiversityTracker(
                top_k=int(self.params.get("t_diversity_top_k", 5)),
                pairwise_sample_limit=int(self.params.get("t_diversity_hamming_sample_limit", 4096)),
            )
        return self.t_diversity_tracker.record_generation(gen=gen, population=self.population)

    def _build_t_diversity_run_id(self) -> str:
        instance_name = str(self.params.get("instance_name", self.data.get("instance_name", "instance")))
        sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", instance_name).strip("_") or "instance"
        seed_val = self.params.get("random_seed", "na")
        return f"{self.algorithm_name}_{sanitized}_seed{seed_val}"

    def check_legality(self, chrom: Chromosome) -> bool:
        """
        合法性检查：
        1. 长度匹配 (len(A) == len(P) == active_tasks)
        2. P 中目标次数 == 子任务数
        """
        T, A, P = chrom
        active_tasks = self.helper.build_active_tasks(T)
        
        # 1. 长度检查
        if len(A) != len(active_tasks) or len(P) != len(active_tasks):
            return False
            
        # 2. P 次数检查
        expected_counts = {}
        for idx, val in enumerate(T):
            if val == 1:
                expected_counts[idx + 1] = len(self.helper.target_to_tasks_map[idx + 1])
        
        actual_counts = {}
        for tid in P:
            actual_counts[tid] = actual_counts.get(tid, 0) + 1
            
        # 比较字典
        # 注意：expected_counts 可能包含 P 中没有的 key (如果 T 选中但 P 还没修复好，虽然 generate 中修复了)
        # 或者 P 中有多余的 key。
        if len(actual_counts) != len(expected_counts):
            return False
        
        for tid, count in expected_counts.items():
            if actual_counts.get(tid, 0) != count:
                return False
                
        return True

    def _report_population_status(self):
        """
        统计并打印当前种群的状态，包括：
        1. 平均适应度
        2. 可行解比例 (Feasibility Rate)
        3. 可行解中的平均适应度
        4. 种群中 T 的多样性（有多少种不同的目标组合）
        """
        if not self.population:
            return

        pop_size = len(self.population)
        all_fitness = [ind['fitness'] for ind in self.population]
        feasible_inds = [ind for ind in self.population if ind.get('feasible')]
        num_feasible = len(feasible_inds)

        avg_fitness = sum(all_fitness) / pop_size
        feasibility_rate = (num_feasible / pop_size) * 100

        avg_feasible_fitness = 0.0
        if num_feasible > 0:
            avg_feasible_fitness = sum(ind['fitness'] for ind in feasible_inds) / num_feasible

        # 统计 T 的多样性（判断种群是否陷入单一的目标集合）
        unique_T = len(set(tuple(ind['chrom'][0]) for ind in self.population))
        unique_chrom = len({self._chrom_to_key(ind['chrom']) for ind in self.population})

        print(f"  Pop Avg Fitness: {avg_fitness:.4f}")
        print(f"  Feasibility Rate: {feasibility_rate:.2f}% ({num_feasible}/{pop_size})")
        if num_feasible > 0:
            print(f"  Avg Feasible Fitness: {avg_feasible_fitness:.4f}")
        print(f"  Unique T only: {unique_T}/{pop_size}")
        print(f"  Unique Chrom: {unique_chrom}/{pop_size}")
        print(f"  Current Best (Global): {self.best_fitness:.4f} | Best Feasible: {self.best_feasible:.4f}")
        print("-" * 25)

    def run(self):
        start_time = time.time()
        print(f"Start Memetic Algorithm with Pop Size: {self.params['pop_size']}")
        self._print_module_flags()
        self.t_diversity_history = []
        self.t_diversity_artifacts = {}
        self.t_route_contribution_artifacts = {}
        self.t_diversity_tracker = TLayerDiversityTracker(
            top_k=int(self.params.get("t_diversity_top_k", 5)),
            pairwise_sample_limit=int(self.params.get("t_diversity_hamming_sample_limit", 4096)),
        )
        self.t_route_tracker = TRouteContributionTracker()
        # 1. 初始化种群
        raw_pop = self.initializer.generate_population(self.params['pop_size'])
        self.population = [
            self._evaluate_and_wrap(c, origin_route="other", origin_generation=0)
            for c in raw_pop
        ]
        self._refresh_population_virtual()
        # 更新初始最优
        # Sort by lexicographic rank key.
        self.population.sort(key=self._wrapper_rank_key, reverse=True)
        self._report_population_status()
        # Use lexicographic dominance for incumbent update.
        self._update_global_best_from_wrapper(self.population[0])
        if self.has_feasible and self.best_evaluated is not None and self.best_evaluated.feasible:
            self.quality_early_stop_last_improve_gen = 0
        init_t_stats = self._compute_t_diversity_stats(gen=0)
        self.t_diversity_history.append(init_t_stats)
        print(
            "Gen 0 | T Diversity -> UniqueT {u}/{n} ({ur:.2%}) | "
            "Dominant {dr:.2%} | Entropy {e:.3f} | EffT {et:.2f} | Mean|T| {mt:.2f}".format(
                u=init_t_stats["unique_t"],
                n=init_t_stats["pop_size"],
                ur=init_t_stats["unique_ratio"],
                dr=init_t_stats["dominant_ratio"],
                e=init_t_stats["entropy"],
                et=init_t_stats["effective_t"],
                mt=init_t_stats["mean_selected_targets"],
            )
        )

        # init diversity diagnostics
        t_groups = {}
        for indiv in self.population:
            t_key = tuple(indiv['chrom'][0])
            t_groups.setdefault(t_key, []).append(indiv)
        print("Init diversity diagnostics:")
        for t_key, inds in t_groups.items():
            uniq_a = len({tuple(ind['chrom'][1]) for ind in inds})
            uniq_p = len({tuple(ind['chrom'][2]) for ind in inds})
            uniq_c = len({self._chrom_to_key(ind['chrom']) for ind in inds})
            print(f"  T={t_key} | count={len(inds)} | uniqA={uniq_a} | uniqP={uniq_p} | uniqChrom={uniq_c}")

        # 2. 进化主循环
        generation_cap = int(self.params["max_gens"])
        if self._stopping_boundary(0):
            generation_cap = 0
        for gen in range(1, generation_cap + 1):
            if self.t_route_tracker is not None:
                self.t_route_tracker.start_generation(gen=gen, population=self.population)
            self.a_ls_gen_attempts = 0
            self.a_ls_gen_ub_prunes = 0
            self.a_ls_gen_lb_prunes = 0
            self.a_ls_gen_evals = 0
            explore_stats = {
                "calls": 0,               # times the explore route is selected
                "children": 0,            # valid children produced by explore route
                "new_t_vs_p1": 0,         # accepted T differs from parent1 T
                "novel_t_vs_pop": 0,      # accepted T not in current generation buckets
                "trial_total": 0,         # total retry trials
                "hamming_sum": 0.0,       # sum of Hamming distances between accepted T and parent1 T
                "ub_prunes": 0,           # number of T candidates pruned by UB in explore route
                "fallbacks": 0,           # accepted_T comes from fallback path after retries
                "baseline_trials": 0,     # explore T candidates sampled from baseline crossover+mutation
                "tcwc_trials": 0,         # explore T candidates sampled from TCWC
                "local_trials": 0,        # explore T candidates sampled from local neighborhood
                "rr_trials": 0,           # explore T candidates sampled from ruin-recreate
                "baseline_accepts": 0,    # accepted T source == baseline
                "tcwc_accepts": 0,        # accepted T source == tcwc
                "local_accepts": 0,       # accepted T source == local
                "rr_accepts": 0,          # accepted T source == ruin-recreate
            }
            for indiv in self.population:
                indiv["age"] = int(indiv.get("age", 0)) + 1
            self._refresh_population_virtual()
            self._ub_prune_enabled = gen > self.ub_disable_gens
            buckets = self._build_T_buckets()

            # 生成子代
            offspring = []
            offspring_t_keys = set()
            attempts = 0
            target_offspring_size = self.params['pop_size']

            while len(offspring) < target_offspring_size and attempts < target_offspring_size * 5:
                attempts += 1
                child_wrapper = None

                use_explore_route = True
                if self.fixed_t_refinement_enabled:
                    use_explore_route = random.random() < self.params['p_T']
                if use_explore_route:
                    if self.t_route_tracker is not None:
                        self.t_route_tracker.record_attempt("explore_T")
                    # T 探索型：全局锦标赛选父母
                    explore_stats["calls"] += 1
                    k = min(self.t_tournament_k, len(self.population))
                    pool = random.sample(self.population, k)
                    parent1 = max(pool, key=self._wrapper_rank_key)
                    pool = random.sample(self.population, k)
                    parent2 = max(pool, key=self._wrapper_rank_key)

                    p1_chrom = parent1['chrom']
                    p2_chrom = parent2['chrom']

                    T1 = p1_chrom[0]
                    max_trials = max(1, int(self.params.get("t_retry_max", 5)))

                    accepted_T = None
                    accepted_src = None
                    new_T_candidates = []
                    pruned_t_candidates = []

                    for _ in range(max_trials):
                        explore_stats["trial_total"] += 1
                        T_new, src = self._sample_explore_t_candidate(p1_chrom, p2_chrom)

                        if src == "tcwc":
                            explore_stats["tcwc_trials"] += 1
                        elif src == "baseline":
                            explore_stats["baseline_trials"] += 1
                        elif src.startswith("local_"):
                            explore_stats["local_trials"] += 1
                        elif src == "ruin_recreate":
                            explore_stats["rr_trials"] += 1
                        if tuple(T_new) not in buckets:
                            new_T_candidates.append((T_new, src))

                        if tuple(T_new) == tuple(T1):
                            accepted_T = T_new
                            accepted_src = src
                            break
                        if not self._ub_prune_enabled:
                            accepted_T = T_new
                            accepted_src = src
                            break
                        incumbent_feasible_primary = self._current_best_feasible_primary_obj()
                        if incumbent_feasible_primary is None:
                            accepted_T = T_new
                            accepted_src = src
                            break

                        ub_val = self._get_upper_bound(T_new)
                        self.prune_calls += 1
                        ub_threshold = incumbent_feasible_primary - self._get_t_ub_slack(gen)
                        # Prune against incumbent primary objective only.
                        if ub_val < ub_threshold:
                            self.prune_hits += 1
                            explore_stats["ub_prunes"] += 1
                            pruned_t_candidates.append((T_new, src, ub_val))
                            continue
                        accepted_T = T_new
                        accepted_src = src
                        break

                    if accepted_T is None:
                        explore_stats["fallbacks"] += 1
                        if pruned_t_candidates:
                            best_pruned = max(pruned_t_candidates, key=lambda item: item[2])
                            accepted_T, accepted_src = best_pruned[0], best_pruned[1]
                        elif new_T_candidates:
                            accepted_T, accepted_src = random.choice(new_T_candidates)
                        elif buckets:
                            accepted_T = list(random.choice(list(buckets.keys())))
                            accepted_src = "bucket"
                        else:
                            accepted_T = last_T
                            accepted_src = "last"

                    if accepted_T is not None:
                        if tuple(accepted_T) != tuple(T1):
                            explore_stats["new_t_vs_p1"] += 1
                        if tuple(accepted_T) not in buckets:
                            explore_stats["novel_t_vs_pop"] += 1
                        hamming = sum(1 for a, b in zip(accepted_T, T1) if a != b)
                        explore_stats["hamming_sum"] += float(hamming)
                        if accepted_src == "tcwc":
                            explore_stats["tcwc_accepts"] += 1
                        elif accepted_src == "baseline":
                            explore_stats["baseline_accepts"] += 1
                        elif str(accepted_src).startswith("local_"):
                            explore_stats["local_accepts"] += 1
                        elif accepted_src == "ruin_recreate":
                            explore_stats["rr_accepts"] += 1

                    if accepted_T is None:
                        continue

                    accepted_t_key = tuple(int(v) for v in accepted_T)
                    is_novel_t = (accepted_t_key not in buckets) and (accepted_t_key not in offspring_t_keys)
                    hamming_from_parent = sum(1 for a, b in zip(accepted_T, T1) if a != b)
                    move_type = self._explore_move_type_from_source(accepted_src)
                    variant_budget, budget_reason = self._maturation_variant_budget(
                        is_novel_t=is_novel_t,
                        hamming_from_parent=hamming_from_parent,
                        move_type=move_type,
                    )
                    if self.t_maturation_enabled:
                        self.t_maturation_calls += 1
                        if self.t_maturation_mode == "conditional":
                            if budget_reason == "existing_T":
                                self.t_maturation_skipped_existing_T_count += 1
                            elif budget_reason == "low_hamming":
                                self.t_maturation_skipped_low_hamming_count += 1
                            elif budget_reason in {"conditional_ruin", "conditional_hamming"}:
                                self.t_maturation_conditional_triggered_count += 1
                    if variant_budget <= 1:
                        chrom_variants = [self.ops.rebuild_AP_for_T(accepted_T, p1_chrom, p2_chrom)]
                    else:
                        chrom_variants = self._build_explore_ap_variants(
                            accepted_T,
                            p1_chrom,
                            p2_chrom,
                            max_variants=variant_budget,
                        )

                    self.t_maturation_variants_built += len(chrom_variants)
                    candidate_infos: List[Tuple[int, Chromosome, Dict[str, Any], EvaluatedChromosome]] = []
                    for idx, child_chrom in enumerate(chrom_variants):
                        if not self.check_legality(child_chrom):
                            continue
                        if not Accelerator.check_capability_lemma(child_chrom, self.data, self.helper):
                            continue
                        decode_res = self._decode_chromosome(child_chrom)
                        earliest_eval = self._evaluate_formal(
                            child_chrom,
                            decode_res=decode_res,
                            timing_mode="earliest",
                        )
                        candidate_infos.append((idx, child_chrom, decode_res, earliest_eval))

                    if not candidate_infos:
                        continue

                    candidate_infos.sort(key=lambda item: tuple(item[3].rank_key), reverse=True)
                    if self.evaluation_timing_mode == "lp":
                        lp_q = min(len(candidate_infos), max(1, int(self.t_maturation_lp_top_q)))
                        selected_infos = candidate_infos[:lp_q]
                        self.t_maturation_variants_evaluated += len(selected_infos)
                        if self.t_maturation_enabled and self.t_maturation_mode == "conditional":
                            self.t_maturation_lp_saved_estimate += max(
                                0, int(self.t_maturation_variants_full) - int(len(selected_infos))
                            )
                    else:
                        selected_infos = candidate_infos[:1]
                        self.t_maturation_variants_evaluated += len(selected_infos)

                    best_variant_wrapper = None
                    best_variant_eval = None
                    best_variant_idx = 0
                    for idx, child_chrom, decode_res, earliest_eval in selected_infos:
                        if self.evaluation_timing_mode == "lp":
                            cand_eval = self._evaluate_formal(
                                child_chrom,
                                decode_res=decode_res,
                                timing_mode="lp",
                            )
                        else:
                            cand_eval = earliest_eval
                        cand_wrapper = self._annotate_wrapper_origin(
                            self._wrap_evaluated(cand_eval, age=0),
                            origin_route="explore_T",
                            origin_generation=gen,
                        )
                        if best_variant_eval is None or dominates(cand_eval, best_variant_eval):
                            best_variant_eval = cand_eval
                            best_variant_wrapper = cand_wrapper
                            best_variant_idx = idx

                    if best_variant_idx > 0:
                        self.t_maturation_best_not_first_count += 1
                    child_wrapper = best_variant_wrapper
                    explore_stats["children"] += 1
                else:
                    if self.t_route_tracker is not None:
                        self.t_route_tracker.record_attempt("fixed_T_refine")
                    # AP 精修型：按 T 桶分组，同 T 内锦标赛；桶仅 1 个体时无性变异
                    child_wrapper = self._produce_ap_child(buckets, gen=gen)
                    if child_wrapper is None:
                        continue

                if self.t_route_tracker is not None:
                    self.t_route_tracker.record_generated(
                        route=str(child_wrapper.get("origin_route", "other")),
                        wrapper=child_wrapper,
                    )
                offspring.append(child_wrapper)
                offspring_t_keys.add(tuple(int(v) for v in child_wrapper["chrom"][0]))

            # 3. 种群更新 (环境选择)
            combined_pop = self.population + offspring
            for indiv in combined_pop:
                self._refresh_individual_virtual(indiv)
            # Sort by lexicographic rank key.
            combined_pop.sort(key=self._wrapper_rank_key, reverse=True)
            pop_size = self.params['pop_size']
            random_keep = int(pop_size * self.random_survivor_ratio)
            random_keep = min(max(0, random_keep), max(0, pop_size - 1))
            protect_keep = int(pop_size * self.vf_protect_ratio)
            protect_keep = min(max(0, protect_keep), max(0, pop_size - random_keep - 1))
            elite_keep = pop_size - random_keep - protect_keep
            elite_keep = max(1, elite_keep)
            elites = self._select_elites_with_t_cap(combined_pop, elite_keep)

            selected_ids = {id(ind) for ind in elites}
            remainder = [ind for ind in combined_pop if id(ind) not in selected_ids]

            protected = []
            if protect_keep > 0 and remainder:
                young_time_pool = [
                    ind for ind in remainder
                    if (not ind.get("feasible", False))
                    and self._is_time_violation(ind.get("violation"))
                    and int(ind.get("age", 0)) <= self.vf_warmup_gens
                ]
                if young_time_pool:
                    young_time_pool.sort(key=self._wrapper_rank_key, reverse=True)
                    protected = young_time_pool[:min(protect_keep, len(young_time_pool))]
                    selected_ids.update(id(ind) for ind in protected)

            remainder = [ind for ind in combined_pop if id(ind) not in selected_ids]
            random_survivors = []
            if random_keep > 0 and remainder:
                pick_n = min(random_keep, len(remainder))
                random_survivors = random.sample(remainder, pick_n)
            self.population = elites + protected + random_survivors
            if len(self.population) < pop_size:
                fill_n = pop_size - len(self.population)
                fill_pool = [ind for ind in combined_pop if id(ind) not in {id(x) for x in self.population}]
                self.population.extend(fill_pool[:fill_n])
            # Sort by lexicographic rank key.
            self.population.sort(key=self._wrapper_rank_key, reverse=True)
            self._refresh_population_virtual()

            # 4. 精英局部搜索（仅对前若干可行个体）
            local_search_enabled = bool(self.ls_enable_p or self.ls_enable_a or self.ls_enable_relay)
            if local_search_enabled and gen % self.local_search_every == 0:
                ls_avg_improve = self._apply_local_search_on_elites(gen=gen)
            else:
                self.ls_sampled_feasible = 0
                self.ls_sampled_infeasible = 0
                ls_avg_improve = 0.0

            # 4.5 低频 fixed-T exact intensification（仅作用于少量顶层可行个体）
            exact_every = max(0, int(self.params.get("exact_intensify_every", 10)))
            if not self.restricted_milp_enabled:
                exact_every = 0
            exact_top_k = max(0, int(self.exact_max_candidates_per_call))
            if exact_every > 0 and exact_top_k > 0 and (gen % exact_every == 0):
                elite_feasible_indices = self._select_exact_candidate_indices(exact_top_k)
                if elite_feasible_indices:
                    selected_t_keys = [
                        tuple(int(v) for v in self.population[idx]["chrom"][0])
                        for idx in elite_feasible_indices
                    ]
                    distinct_t_count = len(set(selected_t_keys))
                    repeated_t_count = max(0, len(selected_t_keys) - distinct_t_count)
                    self.exact_distinct_T_candidates_count += int(distinct_t_count)
                    self.exact_repeated_T_candidates_count += int(repeated_t_count)

                exact_updated = False
                for idx in elite_feasible_indices:
                    if self.t_route_tracker is not None:
                        self.t_route_tracker.record_attempt("exact_intensification")
                    current_indiv = self.population[idx]
                    if self.exact_crossgen_dedup_enabled:
                        current_t_signature = 0
                        for val in current_indiv["chrom"][0]:
                            current_t_signature = (current_t_signature << 1) | (1 if int(val) != 0 else 0)
                        self.exact_seen_t_signatures.add(current_t_signature)
                    attempt_t0 = time.perf_counter()
                    try:
                        self.exact_calls += 1
                        candidate_record = self.build_fixed_t_exact_candidate(
                            current_indiv,
                            time_limit_stage1=float(self.params.get("exact_intensify_time_limit_stage1", 5.0)),
                            time_limit_stage2=float(self.params.get("exact_intensify_time_limit_stage2", 5.0)),
                            quiet=bool(self.params.get("exact_intensify_quiet", True)),
                            exact=True,
                            mipgap=float(self.params.get("exact_intensify_mipgap", 0.0)),
                            threshold=float(self.params.get("exact_intensify_threshold", 0.5)),
                        )
                    except Exception as exc:
                        elapsed_sec = max(0.0, time.perf_counter() - attempt_t0)
                        self.exact_status_counts["unavailable"] += 1
                        self.exact_time_total_sec += elapsed_sec
                        self.exact_time_by_status["unavailable"] += elapsed_sec
                        exc_name = type(exc).__name__
                        self._bump_exact_rejection_reason(f"bridge_exception:{exc_name}")
                        self.exact_last_candidate_summary = {
                            "timing_mode": self.evaluation_timing_mode,
                            "exact_F1_if_available": None,
                            "evaluator_F1": None,
                            "delta_if_available": None,
                            "status": "bridge_exception",
                            "error_type": exc_name,
                            "error_message": str(exc),
                        }
                        continue

                    status = candidate_record.get("exact_status_class", "unavailable")
                    if status not in {"stage2_exact", "stage1_only", "unavailable"}:
                        status = "unavailable"
                    elapsed_sec = None
                    exact_meta = candidate_record.get("exact_meta")
                    if isinstance(exact_meta, dict):
                        elapsed_meta = exact_meta.get("elapsed_time_sec")
                        if isinstance(elapsed_meta, (int, float)):
                            elapsed_meta = float(elapsed_meta)
                            if math.isfinite(elapsed_meta) and elapsed_meta >= 0.0:
                                elapsed_sec = elapsed_meta
                    if elapsed_sec is None:
                        elapsed_sec = max(0.0, time.perf_counter() - attempt_t0)

                    self.exact_status_counts[status] += 1
                    self.exact_time_total_sec += elapsed_sec
                    self.exact_time_by_status[status] += elapsed_sec
                    if status in {"stage2_exact", "stage1_only"}:
                        self.exact_success_count += 1

                    if not bool(candidate_record.get("candidate_available", False)):
                        self._bump_exact_rejection_reason("candidate_unavailable")
                        continue
                    candidate_wrapper = candidate_record.get("candidate_wrapper")
                    if not isinstance(candidate_wrapper, dict):
                        self._bump_exact_rejection_reason("candidate_wrapper_missing")
                        continue
                    self.exact_candidate_generated_count += 1
                    if self.t_route_tracker is not None:
                        self.t_route_tracker.record_generated("exact_intensification", candidate_wrapper)

                    candidate_eval_obj = candidate_record.get("candidate_evaluated")
                    if isinstance(candidate_eval_obj, EvaluatedChromosome):
                        candidate_eval = candidate_eval_obj
                    else:
                        candidate_eval = self._wrapper_to_evaluated(candidate_wrapper)
                    current_eval = self._wrapper_to_evaluated(current_indiv)
                    evaluation_meta = candidate_record.get("evaluation_meta")
                    timing_mode = None
                    exact_primary = None
                    heuristic_primary = None
                    delta_primary = None
                    if isinstance(evaluation_meta, dict):
                        timing_mode = evaluation_meta.get("timing_mode")
                        exact_primary = evaluation_meta.get("exact_primary_objective")
                        heuristic_primary = evaluation_meta.get("heuristic_primary_obj")
                        delta_primary = evaluation_meta.get("delta_primary_vs_exact")
                    timing_mode_key = str(timing_mode or self.evaluation_timing_mode)
                    self.exact_candidate_eval_timing_modes[timing_mode_key] = (
                        int(self.exact_candidate_eval_timing_modes.get(timing_mode_key, 0)) + 1
                    )
                    self.exact_last_candidate_summary = {
                        "timing_mode": timing_mode_key,
                        "exact_F1_if_available": exact_primary,
                        "evaluator_F1": heuristic_primary,
                        "delta_if_available": delta_primary,
                        "status": status,
                    }

                    if dominates(candidate_eval, current_eval):
                        replacement = deepcopy(candidate_wrapper)
                        replacement["age"] = int(current_indiv.get("age", 0))
                        self._annotate_wrapper_origin(replacement, "exact_intensification", gen)
                        self._refresh_individual_virtual(replacement)
                        self.population[idx] = replacement
                        self.exact_improvements += 1
                        self.exact_candidate_accepted_count += 1
                        if status in {"stage2_exact", "stage1_only"}:
                            self.exact_improvement_counts[status] += 1
                        exact_updated = True
                    else:
                        self.exact_candidate_rejected_count += 1
                        self._bump_exact_rejection_reason(
                            self._classify_exact_candidate_rejection(candidate_eval, current_eval)
                        )

                if exact_updated:
                    self.population.sort(key=self._wrapper_rank_key, reverse=True)
                    self._refresh_population_virtual()

            # 记录本代最优
            current_best = self.population[0]
            improved_global = self._update_global_best_from_wrapper(current_best)
            if improved_global:
                if self.has_feasible and self.best_evaluated is not None and self.best_evaluated.feasible:
                    self.quality_early_stop_last_improve_gen = int(gen)
                if self.t_route_tracker is not None and int(current_best.get("origin_generation", -1)) == int(gen):
                    self.t_route_tracker.record_incumbent_improvement(current_best.get("origin_route"))
                print(f"Gen {gen}: New Best Fitness = {self.best_fitness:.4f}")

            self.history_best.append(self.best_fitness)
            self.generation_count = int(gen)
            if self.t_route_tracker is not None:
                self.t_route_tracker.record_survivors(gen=gen, population=self.population)
                self.t_route_tracker.finish_generation()
            t_stats = self._compute_t_diversity_stats(gen=gen)
            self.t_diversity_history.append(t_stats)
            if self.t_diversity_every > 0 and gen % self.t_diversity_every == 0:
                print(
                    "Gen {gen} | T Diversity -> UniqueT {u}/{n} ({ur:.2%}) | "
                    "Dominant {dr:.2%} | Entropy {e:.3f} | EffT {et:.2f} | Mean|T| {mt:.2f}".format(
                        gen=gen,
                        u=t_stats["unique_t"],
                        n=t_stats["pop_size"],
                        ur=t_stats["unique_ratio"],
                        dr=t_stats["dominant_ratio"],
                        e=t_stats["entropy"],
                        et=t_stats["effective_t"],
                        mt=t_stats["mean_selected_targets"],
                    )
                )

            if self.params.get('log_metrics'):
                log_every = int(self.params.get('log_every', 1))
                if log_every <= 0:
                    log_every = 1
                if gen % log_every == 0:
                    mean_fit, std_fit, unique_chrom_cnt, unique_t_cnt = self._population_stats()
                    print(
                        "Gen {gen} | Best {best:.4f} | Mean {mean:.4f} | Std {std:.4f} | "
                        "Unique T {uniq_t} | Unique Chrom {uniq_c} | LS Improvement {ls:.4f}".format(
                            gen=gen,
                            best=self.best_fitness,
                            mean=mean_fit,
                            std=std_fit,
                            uniq_t=unique_t_cnt,
                            uniq_c=unique_chrom_cnt,
                            ls=ls_avg_improve,
                        )
                    )
                    print(
                        "    LS sampled feasible/infeasible: {f}/{inf}".format(
                            f=self.ls_sampled_feasible,
                            inf=self.ls_sampled_infeasible,
                        )
                    )
                    if self.log_explore_metrics:
                        calls = max(1, int(explore_stats["calls"]))
                        avg_trials = explore_stats["trial_total"] / calls
                        avg_hamming = explore_stats["hamming_sum"] / calls
                        print(
                            "    Explore route | calls:{c} children:{ch} newT_vs_p1:{n1} "
                            "novelT_vs_pop:{n2} avg_trials:{at:.2f} avg_hamming:{ah:.2f} "
                            "UB_prunes:{ub} fallbacks:{fb}".format(
                                c=explore_stats["calls"],
                                ch=explore_stats["children"],
                                n1=explore_stats["new_t_vs_p1"],
                                n2=explore_stats["novel_t_vs_pop"],
                                at=avg_trials,
                                ah=avg_hamming,
                                ub=explore_stats["ub_prunes"],
                                fb=explore_stats["fallbacks"],
                            )
                        )
                        print(
                            "      mode:{mode} | sampled baseline/tcwc/local/rr: {bs}/{ts}/{ls}/{rr} | "
                            "accepted baseline/tcwc/local/rr: {ba}/{ta}/{la}/{ra}".format(
                                mode=self.explore_t_mode,
                                bs=explore_stats["baseline_trials"],
                                ts=explore_stats["tcwc_trials"],
                                ls=explore_stats["local_trials"],
                                rr=explore_stats["rr_trials"],
                                ba=explore_stats["baseline_accepts"],
                                ta=explore_stats["tcwc_accepts"],
                                la=explore_stats["local_accepts"],
                                ra=explore_stats["rr_accepts"],
                            )
                        )
                    # Temporary mute: pruning-related per-generation stats.
                    # print(
                    #     "    A-LS (inject) attempts/UB-prune/LB-prune/evals: {a}/{u}/{l}/{e}".format(
                    #         a=self.a_ls_gen_attempts,
                    #         u=self.a_ls_gen_ub_prunes,
                    #         l=self.a_ls_gen_lb_prunes,
                    #         e=self.a_ls_gen_evals,
                    #     )
                    # )

            if self._stopping_boundary(gen):
                break

            # 时间限制检查
            if self.params.get('time_limit') and (time.time() - start_time) > self.params['time_limit']:
                print("Time limit reached.")
                break
            if self._should_quality_early_stop(gen):
                print(
                    "Quality early stop triggered at gen {gen}: no lexicographic incumbent "
                    "improvement for {stall} generations.".format(
                        gen=int(gen),
                        stall=int(gen) - int(self.quality_early_stop_last_improve_gen),
                    )
                )
                break

        print(f"End. Best Fitness: {self.best_fitness}")
        if self.has_feasible:
            print(f"Best Feasible Fitness: {self.best_feasible}")
        # Temporary mute: pruning-related final summary stats.
        # print(f"UB prune calls: {self.prune_calls}, hits: {self.prune_hits}")
        # print(f"TA-UB prune calls: {self.prune_ta_calls}, hits: {self.prune_ta_hits}")
        print(f"Local search calls: {self.ls_calls}, neutral skips: {self.ls_neutral_skips}")
        # print(
        #     "A-LS inject totals | attempts: {a}, UB prunes: {u}, LB prunes: {l}, evals: {e}".format(
        #         a=self.a_ls_attempts,
        #         u=self.a_ls_ub_prunes,
        #         l=self.a_ls_lb_prunes,
        #         e=self.a_ls_evals,
        #     )
        # )
        print(
            "Exact intensify | calls={calls} improvements={impr} | "
            "status s2/s1/unavail={s2}/{s1}/{su} | improve s2/s1={is2}/{is1} | "
            "time total={tt:.3f}s s2={t2:.3f}s s1={t1:.3f}s unavail={tu:.3f}s".format(
                calls=self.exact_calls,
                impr=self.exact_improvements,
                s2=self.exact_status_counts["stage2_exact"],
                s1=self.exact_status_counts["stage1_only"],
                su=self.exact_status_counts["unavailable"],
                is2=self.exact_improvement_counts["stage2_exact"],
                is1=self.exact_improvement_counts["stage1_only"],
                tt=self.exact_time_total_sec,
                t2=self.exact_time_by_status["stage2_exact"],
                t1=self.exact_time_by_status["stage1_only"],
                tu=self.exact_time_by_status["unavailable"],
            )
        )
        timing_lp_avg = (
            self.timing_lp_total_time / self.timing_lp_cache_misses
            if self.timing_lp_cache_misses > 0
            else 0.0
        )
        timing_lp_hit_rate = (
            float(self.timing_lp_cache_hits) / float(self.timing_lp_calls)
            if self.timing_lp_calls > 0
            else 0.0
        )
        print(
            "Timing LP | eval_mode={emode} screen_mode={smode} cache={cache} | "
            "calls={calls} hits={hits} misses={misses} hit_rate={hit_rate:.3f} | "
            "time total={tt:.3f}s avg_miss={avg:.6f}s | warnings={warns} infeasible_after_decoder={bad}".format(
                emode=self.evaluation_timing_mode,
                smode=self.screening_timing_mode,
                cache=self.use_timing_lp_cache,
                calls=self.timing_lp_calls,
                hits=self.timing_lp_cache_hits,
                misses=self.timing_lp_cache_misses,
                hit_rate=timing_lp_hit_rate,
                tt=self.timing_lp_total_time,
                avg=timing_lp_avg,
                warns=self.timing_lp_warning_count,
                bad=self.timing_lp_infeasible_after_decoder_feasible_count,
            )
        )
        if bool(self.params.get("write_t_diversity_artifacts", True)) and self.t_diversity_tracker is not None:
            project_root = Path(__file__).resolve().parents[2]
            runtime_sec = max(0.0, time.time() - start_time)
            route_artifacts = {}
            route_extra_payload = None
            if self.t_route_tracker is not None:
                route_artifacts = self.t_route_tracker.write_csv(
                    output_dir=Path(self.params["artifact_dir"]),
                    run_id=self.params.get("run_id") or self._build_t_diversity_run_id(),
                )
                self.t_route_contribution_artifacts = dict(route_artifacts)
                route_extra_payload = {
                    "route_contribution_history": list(self.t_route_tracker.per_generation),
                }
            self.t_diversity_artifacts = self.t_diversity_tracker.write_artifacts(
                output_dir=Path(self.params["artifact_dir"]),
                run_id=self.params.get("run_id") or self._build_t_diversity_run_id(),
                run_config={
                    "algorithm_name": self.algorithm_name,
                    "evaluation_timing_mode": self.evaluation_timing_mode,
                    "screening_timing_mode": self.screening_timing_mode,
                    "population_size": int(self.params.get("pop_size", 0)),
                    "max_gens": int(self.params.get("max_gens", 0)),
                    "local_search_every": int(self.local_search_every),
                    "exact_intensify_every": int(self.params.get("exact_intensify_every", 0)),
                    "random_seed": self.params.get("random_seed"),
                    "instance_name": self.params.get("instance_name", self.data.get("instance_name")),
                },
                final_summary=self.build_run_summary(runtime_sec=runtime_sec),
                extra_payload=route_extra_payload,
            )
            if route_artifacts:
                self.t_diversity_artifacts.update(route_artifacts)
        return self.best_individual, self.best_fitness, self.history_best
