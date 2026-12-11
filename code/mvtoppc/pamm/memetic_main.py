"""Active PAMM population search adapted to the mvTOPpc objective."""

import math
import random
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from route_bridge import encode_routes

from .accelerator import Accelerator
from .closed_donor import ClosedDonor
from .decode import TIME_TOLERANCE, translate_encoding
from .fitness import dominates, evaluate_chromosome
from .initialization import PopulationInitializer
from .local_search import local_search_P, relay_pattern_consolidation, used_uav_bundle_swap
from .me_operator import Chromosome, EvolutionOperators
from .problem import export_solution
from .regret_restart import RegretRestart
from .route_tools import RouteTools
from .targeted_reinsertion import TargetedReinsertion


class SearchTimeLimit(Exception):
    """The cooperative search deadline elapsed."""


class MemeticAlgorithm:
    def __init__(self, data, params, *, deadline=None, on_incumbent=None, instance=None, on_restart=None):
        self.data = data
        self.params = dict(params)
        self.params.setdefault("pop_size", self.params.get("population_size", 100))
        self.params.setdefault("max_gens", 200)
        self.params.setdefault("p_T", 0.5)
        if self.params["pop_size"] < 1 or self.params["max_gens"] < 0:
            raise ValueError("pop_size must be positive and max_gens nonnegative.")
        if params.get("restricted_milp_enabled", False):
            raise ValueError("The restricted MILP is unavailable for mvTOPpc.")
        self.deadline = deadline
        self.on_incumbent = on_incumbent
        self.instance = instance
        self.on_restart = on_restart
        self.targeted_reinsertion = None
        self.targeted_every = int(params.get("targeted_reinsertion_every", 0))
        self.targeted_slice_s = float(params.get("targeted_reinsertion_slice_s", 0.05))
        if self.targeted_every < 0:
            raise ValueError("targeted_reinsertion_every must be nonnegative.")
        if self.targeted_every and (instance is None or not math.isfinite(self.targeted_slice_s)
                                    or self.targeted_slice_s <= 0):
            raise ValueError("Targeted reinsertion requires an instance and a positive finite slice.")
        self.regret_restart = None
        self.regret_stall_s = float(params.get("regret_restart_stall_s", 0))
        self.regret_budget_s = float(params.get("regret_restart_budget_s", 2))
        self.regret_slots = int(params.get("regret_restart_slots", 4))
        if not math.isfinite(self.regret_stall_s) or self.regret_stall_s < 0:
            raise ValueError("regret_restart_stall_s must be finite and nonnegative.")
        if self.regret_stall_s and (instance is None or self.regret_slots < 1
                                    or not math.isfinite(self.regret_budget_s) or self.regret_budget_s <= 0):
            raise ValueError("Regret restart requires an instance, at least one slot and a positive finite budget.")
        self.regret_last_event = 0.0
        self.reward_ceiling = sum(max(0, reward) for reward in data["target_rewards"])
        self.closed_donor = None
        self.closed_donor_every = int(params.get("closed_donor_every", 0))
        self.closed_donor_slice_s = float(params.get("closed_donor_slice_s", 0.08))
        self.closed_donor_archive_size = int(params.get("closed_donor_archive_size", 8))
        if self.closed_donor_every < 0:
            raise ValueError("closed_donor_every must be nonnegative.")
        if self.closed_donor_every and (
            instance is None or not math.isfinite(self.closed_donor_slice_s)
            or self.closed_donor_slice_s <= 0 or self.closed_donor_archive_size < 1
        ):
            raise ValueError("Closed donor requires an instance, a positive finite slice and a nonempty archive.")
        self.stop_reason = "generation_limit"
        self.H_val = data["route_limit"]
        self.initializer = PopulationInitializer(data, init_mode=params.get("init_mode", "mixed"))
        self.helper = self.initializer
        self.ops = EvolutionOperators(data, self.helper)
        self.ops.set_rebuild_a_options(params)
        self.population = []
        self.best_evaluated = None
        self.best_individual = None
        self.best_fitness = None
        self.best_feasible = None
        self.history_best = []
        self.generation_count = 0
        self.stats = Counter()
        self.local_search_runtime_sec = 0.0
        self.fixed_t_children_generated = 0
        self.fixed_t_children_changed_T_count = 0
        self.t_move_recombine_count = 0
        self.t_move_local_count = 0
        self.t_move_ruin_recreate_count = 0

        self.ls_enable_p = bool(params.get("ls_enable_p", True))
        self.ls_enable_a = bool(params.get("ls_enable_a", True))
        self.ls_enable_relay = self.ls_enable_a and bool(params.get("ls_enable_relay", True))
        self.neutral_filter_enabled = bool(params.get("neutral_filter_enabled", True))
        self.fixed_t_refinement_enabled = bool(params.get("fixed_t_refinement_enabled", True))
        self.constructive_init_ratio = float(params.get("constructive_init_ratio", 0.2))
        if not 0 <= self.constructive_init_ratio <= 1:
            raise ValueError("constructive_init_ratio must lie in [0, 1].")
        self.t_bucket_survivor_cap_ratio = float(params.get("t_bucket_survivor_cap_ratio", 0.4))
        self.random_survivor_ratio = float(params.get("random_survivor_ratio", 0.1))
        self.ub_disable_gens = int(params.get("ub_disable_gens", 10))
        self.t_ub_anneal_generations = max(1, int(params.get("t_ub_anneal_generations", self.params["max_gens"])))
        self.t_ub_slack_ratio_start = float(params.get("t_ub_slack_ratio_start", 0.15))
        self.t_ub_slack_ratio_end = float(params.get("t_ub_slack_ratio_end", 0.03))
        self.t_tournament_k = max(2, int(params.get("t_tournament_k", 2)))
        self.t_explore_move_mix = params.get("t_explore_move_mix", {"recombine": 0.7, "local": 0.2, "ruin_recreate": 0.1})
        self.t_local_move_mix = params.get("t_local_move_mix", {"add": 0.35, "drop": 0.25, "swap": 0.4})
        self.t_candidate_pool_size = int(params.get("t_candidate_pool_size", 5))
        self.t_score_noise = float(params.get("t_score_noise", 0.10))
        self.t_rr_min_remove = int(params.get("t_rr_min_remove", 1))
        self.t_rr_max_remove = int(params.get("t_rr_max_remove", 3))
        self.t_mut_prob = float(params.get("t_mut_prob", 0.05))
        self.a_inject_mut_prob = float(params.get("a_inject_mut_prob", 0.25))
        self.a_inject_max_flips = int(params.get("a_inject_max_flips", 3))
        self.a_inject_prefer_unused_prob = float(params.get("a_inject_prefer_unused_prob", 0.7))

    def _check_deadline(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise SearchTimeLimit

    def _evaluate_formal(self, chrom):
        self._check_deadline()
        decoded = translate_encoding(chrom, self.data)
        self.stats["decoder_calls"] += 1
        evaluated = evaluate_chromosome(chrom, self.data, decode_result=decoded)
        if evaluated.feasible:
            self.stats["feasible_decode_calls"] += 1
            if self.best_feasible is None or evaluated.primary_obj > self.best_feasible:
                self.best_feasible = evaluated.primary_obj
                if self.regret_restart is not None:
                    self.regret_last_event = time.monotonic()
                if self.on_incumbent is not None:
                    self.on_incumbent(export_solution(chrom, decoded, self.data))
        else:
            self.stats["infeasible_decode_calls"] += 1
        if self.best_evaluated is None or dominates(evaluated, self.best_evaluated):
            self.best_evaluated = evaluated
            self.best_individual = chrom
            self.best_fitness = evaluated.fitness
        return evaluated

    @staticmethod
    def _wrapper_rank_key(indiv):
        return indiv["evaluated"].rank_key

    @staticmethod
    def _wrap(evaluated):
        return {"chrom": evaluated.chrom, "evaluated": evaluated}

    def _get_upper_bound(self, T):
        return sum(r for r, flag in zip(self.data["target_rewards"], T) if flag)

    def _fast_infeasible_lb_ta(self, T, A, active_tasks):
        """Bound every used route by an MST spanning both depots and its tasks."""
        num_vehicles = self.data["vehicle_count"]
        end = self.data["end_node"]
        nodes = [[0, end] for _ in range(num_vehicles)]
        service = [0.0] * num_vehicles
        for task, vehicle in zip(active_tasks, A):
            k = vehicle - 1
            nodes[k].append(task + 1)
            service[k] += self.data["service_durations"][task]
        for k, route_nodes in enumerate(nodes):
            if len(route_nodes) <= 2:
                continue
            bound = service[k] + self._compute_mst_weight_uav(k, route_nodes)
            if bound > self.H_val + TIME_TOLERANCE:
                self.stats["assignment_lb_rejections"] += 1
                return True
        return False

    def _apply_A_injection_local_search(self, best):
        T, A, P = best.chrom
        active = self.helper.build_active_tasks(T)
        seen = {tuple(A)}
        for _ in range(int(self.params.get("a_inject_trials", 6))):
            trial = self._mutate_A_feasible_injection(T, A, active)
            key = tuple(trial)
            if key in seen:
                continue
            seen.add(key)
            self.stats["assignment_moves_attempted"] += 1
            if self._fast_infeasible_lb_ta(T, trial, active):
                continue
            candidate = self._evaluate_formal((T, trial, P))
            if candidate.feasible:
                return candidate
        return best

    def _apply_local_search_on_elites(self):
        """Use PAMM's rank-weighted sampling and its three assignment neighborhoods."""
        start = time.perf_counter()
        n = len(self.population)
        budget = int(self.params.get("ls_top_k", 0))
        if budget <= 0:
            ratio = float(self.params.get("ls_ratio", 0.15))
            budget = max(1, int(n * ratio)) if ratio > 0 else 0
        weights = [0.1 + 0.7 * (1 - rank / max(1, n - 1)) ** 1.5 for rank in range(n)]
        for idx, wrapper in enumerate(self.population):
            if not wrapper["evaluated"].feasible:
                weights[idx] = min(1, weights[idx] + 0.15)
        chosen = []
        for _ in range(min(n, budget)):
            pick = random.choices(range(n), weights=weights, k=1)[0]
            weights[pick] = 0.0
            chosen.append(pick)

        for idx in sorted(chosen):
            self._check_deadline()
            current = self.population[idx]["evaluated"]
            if current.feasible:
                continue  # A fixed feasible T already fixes the reward.
            before = current
            if self.ls_enable_a:
                rate = float(self.params.get("a_ls_inject_prob", 0.4))
                move = random.random()
                if move < rate:
                    current = self._apply_A_injection_local_search(current)
                else:
                    op = used_uav_bundle_swap
                    if self.ls_enable_relay and move >= rate + (1 - rate) / 2:
                        op = relay_pattern_consolidation
                        self.stats["relay_consolidation_calls"] += 1
                    stats = {}
                    current = op(
                        current.chrom, self.data, self.helper,
                        H=self.H_val, evaluator=self._evaluate_formal,
                        lb_infeasible_fn=self._fast_infeasible_lb_ta, prescreen_stats=stats,
                    )
                    self.stats["assignment_moves_attempted"] += stats.get("attempts", 0)

            if self.ls_enable_p and not current.feasible:
                stats = {}
                try:
                    current = local_search_P(
                        current.chrom, self.data, self.helper,
                        H=self.H_val, evaluator=self._evaluate_formal,
                        neutral_filter_enabled=self.neutral_filter_enabled, stats=stats,
                    )
                finally:
                    self.stats["p_local_search_calls"] += 1
                    self.stats["neutral_checks"] += stats.get("neutral_checks", 0)
                    self.stats["neutral_skips"] += stats.get("neutral_skips", 0)
                    self.stats["effective_moves"] += stats.get("sequencing_moves_attempted", 0)
                    self.stats["decoder_calls_saved"] += stats.get("neutral_skips", 0)
            if dominates(current, before):
                self.population[idx] = self._wrap(current)
                self.stats["local_search_moves_accepted"] += 1

        self.population.sort(key=self._wrapper_rank_key, reverse=True)
        self.local_search_runtime_sec += time.perf_counter() - start

    def _original_routes(self, evaluated):
        nodes = self.data["task_node_ids"]
        vehicles = self.data["vehicle_ids"]
        paths = evaluated.decode_result["schedule_details"]["uav_paths"]
        return {vehicles[k]: tuple(nodes[task] for task in path) for k, path in paths.items()}

    def _apply_regret_restart(self):
        """Recover search diversity after a stall by reseeding the weakest slots."""
        if self.regret_restart is None or self.best_feasible == self.reward_ceiling:
            return
        start = time.monotonic()
        if start - self.regret_last_event < self.regret_stall_s:
            return
        slots = min(self.regret_slots, len(self.population) - 1)
        stop = start + self.regret_budget_s
        if self.deadline is not None:
            stop = min(stop, self.deadline - 0.05)
        if slots <= 0 or stop <= start:
            return

        self.stats["regret_restart_events"] += 1
        self.regret_last_event = start
        customer_ids = self.data["customer_ids"]
        excluded_selections = {
            frozenset(customer for customer, flag in zip(customer_ids, item["chrom"][0]) if flag)
            for item in self.population
        }
        anchor = self.best_evaluated
        anchor_routes = self._original_routes(anchor) if anchor is not None and anchor.feasible else None
        slice_s = (stop - start) / slots
        reseeded = []
        for _ in range(slots):
            seconds = min(slice_s, stop - time.monotonic())
            if seconds <= 0:
                break
            routes = self.regret_restart.propose(anchor_routes, seconds=seconds,
                                                 excluded_selections=excluded_selections)
            if routes is None:
                continue
            chrom = encode_routes(routes, self.data)
            selected = frozenset(customer for customer, flag in zip(customer_ids, chrom[0]) if flag)
            if not selected or selected in excluded_selections:
                raise AssertionError("Regret restart must yield a new nonempty customer set.")
            prior_best = self.best_feasible
            evaluated = self._evaluate_formal(chrom)
            if not evaluated.feasible:
                raise AssertionError("Regret restart must yield a feasible seed.")
            excluded_selections.add(selected)
            reseeded.append(self._wrap(evaluated))
            self.stats["regret_restart_best_updates"] += self.best_feasible != prior_best
        if reseeded:
            self.population[-len(reseeded):] = reseeded
            self.population.sort(key=self._wrapper_rank_key, reverse=True)
            self.stats["regret_restart_injected"] += len(reseeded)

        self.regret_last_event = time.monotonic()
        self.stats["regret_restart_runtime_sec"] += self.regret_last_event - start
        if self.on_restart is not None:
            self.on_restart(self.build_run_summary())

    def _refresh_donor_archive(self):
        """Offer the best distinct feasible customer sets of this generation."""
        if self.closed_donor is None:
            return
        start = time.perf_counter()
        seen = set()
        for item in self.population:
            evaluated = item["evaluated"]
            if not evaluated.feasible:
                break
            selection = tuple(evaluated.chrom[0])
            if selection not in seen:
                seen.add(selection)
                self.closed_donor.observe(self._original_routes(evaluated))
                if len(seen) == self.closed_donor_archive_size:
                    break
        self.stats["closed_donor_runtime_sec"] += time.perf_counter() - start

    def _produce_t_child(self, gen):
        k = min(self.t_tournament_k, len(self.population))
        first = max(random.sample(self.population, k), key=self._wrapper_rank_key)
        second = max(random.sample(self.population, k), key=self._wrapper_rank_key)
        p1, p2 = first["chrom"], second["chrom"]
        parent = first["evaluated"] if first["evaluated"].feasible else second["evaluated"]
        if self.closed_donor is not None:
            self.stats["closed_donor_explore_slots"] += 1
        targeted_slot = False
        if self.targeted_reinsertion is not None:
            self.stats["targeted_reinsertion_explore_slots"] += 1
            targeted_slot = self.stats["targeted_reinsertion_explore_slots"] % self.targeted_every == 0
            if targeted_slot and parent.feasible:
                repaired = self.targeted_reinsertion.propose(self._original_routes(parent),
                                                             seconds=self.targeted_slice_s)
                if repaired is not None:
                    child = encode_routes(repaired, self.data)
                    if tuple(child[0]) == tuple(parent.chrom[0]):
                        raise AssertionError("Targeted reinsertion must change the selected customer set.")
                    return child, ("targeted_reinsertion", parent.primary_obj + 1)
        if (self.closed_donor is not None and not targeted_slot and parent.feasible
                and self.stats["closed_donor_explore_slots"] % self.closed_donor_every == 0):
            start = time.perf_counter()
            transplanted = self.closed_donor.propose(self._original_routes(parent),
                                                     seconds=self.closed_donor_slice_s)
            self.stats["closed_donor_runtime_sec"] += time.perf_counter() - start
            if transplanted is not None:
                child = encode_routes(transplanted, self.data)
                if tuple(child[0]) == tuple(parent.chrom[0]):
                    raise AssertionError("Closed donor must change the selected customer set.")
                return child, ("closed_donor", parent.primary_obj)
        best_pruned = None
        for _ in range(max(1, int(self.params.get("t_retry_max", 5)))):
            self._check_deadline()
            T, _ = self._sample_explore_t_candidate(p1, p2)
            if T == p1[0] or gen <= self.ub_disable_gens or self.best_feasible is None:
                break
            ub = self._get_upper_bound(T)
            self.stats["bound_calls"] += 1
            if ub >= self.best_feasible - self._get_t_ub_slack(gen):
                break
            self.stats["bound_deferred_proposals"] += 1
            if best_pruned is None or ub > best_pruned[0]:
                best_pruned = ub, T
        else:
            T = best_pruned[1]
            self.stats["bound_fallbacks_selected"] += 1
        return self.ops.rebuild_AP_for_T(T, p1, p2), None

    def build_run_summary(self, runtime_sec=None):
        counters = {key: self.stats[key] for key in (
            "decoder_calls", "feasible_decode_calls", "infeasible_decode_calls", "bound_calls",
            "bound_deferred_proposals", "bound_fallbacks_selected", "capability_rejections",
            "assignment_lb_rejections",
            "assignment_moves_attempted", "neutral_checks", "neutral_skips", "effective_moves",
            "decoder_calls_saved", "relay_consolidation_calls", "p_local_search_calls",
            "local_search_moves_accepted",
            "targeted_reinsertion_explore_slots", "targeted_reinsertion_offspring",
            "targeted_reinsertion_survivors", "targeted_reinsertion_best_updates",
            "regret_restart_events", "regret_restart_injected", "regret_restart_best_updates",
            "regret_restart_runtime_sec",
            "closed_donor_explore_slots", "closed_donor_offspring", "closed_donor_survivors",
            "closed_donor_best_updates", "closed_donor_runtime_sec",
        )}
        if self.targeted_reinsertion is not None:
            counters.update(self.targeted_reinsertion.stats)
        if self.regret_restart is not None:
            counters.update(self.regret_restart.stats)
        if self.closed_donor is not None:
            counters.update(self.closed_donor.stats)
        return {
            **counters,
            "stop_reason": self.stop_reason,
            "generation_count": self.generation_count,
            "t_ub_anneal_generations": self.t_ub_anneal_generations,
            "runtime_sec": runtime_sec,
            "best_reward": self.best_feasible,
            "fixed_t_children_generated": self.fixed_t_children_generated,
            "fixed_t_children_changed_T_count": self.fixed_t_children_changed_T_count,
            "recombine_proposals": self.t_move_recombine_count,
            "t_local_proposals": self.t_move_local_count,
            "ruin_recreate_proposals": self.t_move_ruin_recreate_count,
            "local_search_runtime_sec": self.local_search_runtime_sec,
            "module_flags": {
                "mixed_initialization": self.initializer.init_mode == "mixed",
                "constructive_initialization": self.initializer.init_mode == "mixed" and self.constructive_init_ratio > 0,
                "explore_T": True,
                "targeted_reinsertion": bool(self.targeted_every),
                "regret_restart": bool(self.regret_stall_s),
                "closed_donor": bool(self.closed_donor_every),
                "fixed_T_refinement": self.fixed_t_refinement_enabled,
                "local_search_P": self.ls_enable_p,
                "local_search_A": self.ls_enable_a,
                "relay_consolidation": self.ls_enable_relay,
                "neutral_filter": self.neutral_filter_enabled,
                "capability_screening": True,
                "task_set_reward_bound": True,
                "fixed_A_mst_screening": self.ls_enable_a,
                "timing_LP": False,
                "evaluation_cache": False,
                "restricted_milp": False,
            },
        }

    def run(self):
        """Run mixed initialization, T exploration, fixed-T refinement and local repair."""
        if self.deadline is None and self.params.get("time_limit") is not None:
            self.deadline = time.monotonic() + float(self.params["time_limit"])
        if self.targeted_every:
            self.targeted_reinsertion = TargetedReinsertion(
                self.instance, self.deadline, self.params["random_seed"]
            )
        if self.regret_stall_s or self.closed_donor_every:
            seed = int(self.params["random_seed"]) ^ 0x5ED
            tools = (self.targeted_reinsertion.route_tools if self.targeted_reinsertion is not None
                     else RouteTools(self.instance, self.deadline, seed, on_incumbent=None))
        if self.regret_stall_s:
            self.regret_restart = RegretRestart(self.instance, tools, seed)
        if self.closed_donor_every:
            seed = int(self.params["random_seed"]) ^ 0xD0A0
            self.closed_donor = ClosedDonor(self.instance, tools, seed, archive_size=self.closed_donor_archive_size)
        pop_size = self.params["pop_size"]
        ls_every = max(1, int(self.params.get("local_search_every", 5)))
        try:
            for chrom in self.initializer.iter_population(pop_size, self.constructive_init_ratio):
                self.population.append(self._wrap(self._evaluate_formal(chrom)))
            self.population.sort(key=self._wrapper_rank_key, reverse=True)
            self._refresh_donor_archive()
            if self.regret_restart is not None:
                self.regret_last_event = time.monotonic()
            for gen in range(1, self.params["max_gens"] + 1):
                self._check_deadline()
                buckets = self._build_T_buckets()
                offspring = []
                route_offspring = {}
                for _ in range(pop_size * 5):
                    self._check_deadline()
                    use_fixed_t = self.fixed_t_refinement_enabled and random.random() >= self.params["p_T"]
                    if use_fixed_t:
                        chrom, provenance = self._produce_ap_child(buckets, gen=gen), None
                    else:
                        chrom, provenance = self._produce_t_child(gen)
                    if not self.check_legality(chrom):
                        raise AssertionError("PAMM produced an invalid occurrence encoding.")
                    if not Accelerator.check_capability_lemma(chrom, self.data, self.helper):
                        self.stats["capability_rejections"] += 1
                        continue
                    prior_best = self.best_feasible
                    evaluated = self._evaluate_formal(chrom)
                    child = self._wrap(evaluated)
                    if provenance is not None:
                        source, min_reward = provenance
                        if not evaluated.feasible or evaluated.primary_obj < min_reward:
                            raise AssertionError(f"{source} must return a feasible candidate meeting its reward floor.")
                        self.stats[f"{source}_offspring"] += 1
                        self.stats[f"{source}_best_updates"] += self.best_feasible != prior_best
                        route_offspring[id(child)] = source
                    offspring.append(child)
                    if len(offspring) == pop_size:
                        break

                combined = self.population + offspring
                combined.sort(key=self._wrapper_rank_key, reverse=True)
                random_keep = min(pop_size - 1, max(0, int(pop_size * self.random_survivor_ratio)))
                elites = self._select_elites_with_t_cap(combined, pop_size - random_keep)
                selected_ids = {id(item) for item in elites}
                remainder = [item for item in combined if id(item) not in selected_ids]
                self.population = elites + random.sample(remainder, random_keep)
                if route_offspring:
                    for item in self.population:
                        source = route_offspring.get(id(item))
                        if source is not None:
                            self.stats[f"{source}_survivors"] += 1
                self.population.sort(key=self._wrapper_rank_key, reverse=True)

                if (self.ls_enable_p or self.ls_enable_a) and gen % ls_every == 0:
                    self._apply_local_search_on_elites()
                self._apply_regret_restart()
                self._refresh_donor_archive()
                self.history_best.append(self.best_fitness)
                self.generation_count = gen
        except SearchTimeLimit:
            self.stop_reason = "time_limit"
        return self.best_individual, self.best_fitness, self.history_best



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


    def _get_t_ub_slack(self, gen: int) -> float:
        """
        Generation-aware UB slack for T pruning.
        Early generations use larger slack (more exploration),
        then anneal to a smaller slack.
        """
        max_gens = self.t_ub_anneal_generations
        if max_gens <= 1:
            progress = 1.0
        else:
            progress = max(0.0, min(1.0, (gen - 1) / float(max_gens - 1)))
        ratio = self.t_ub_slack_ratio_start + (
            self.t_ub_slack_ratio_end - self.t_ub_slack_ratio_start
        ) * progress
        return max(0.0, ratio) * max(1.0, abs(float(self.best_feasible)))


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
        num_uav = self.data["vehicle_count"]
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

        self.t_move_recombine_count += 1
        T1 = p1_chrom[0]
        T2 = p2_chrom[0]
        T_new = self.ops.crossover_T(T1, T2)
        T_new = self.ops.mutate_T(T_new, p_mut=self.t_mut_prob)
        return T_new, "baseline"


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
        if gen <= self.ub_disable_gens:
            A_child = self.ops.mutate_A_structured(child_chrom, p_mut=float(self.params.get("ap_a_mut_prob", 0.1)))
        return T_child, A_child, P_child
