"""
T-layer diversity diagnostics utilities.

This module is intentionally read-only with respect to search decisions.
It computes per-generation task-selection diversity statistics and writes
artifacts for later diagnosis of early T-collapse.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from datetime import datetime
from itertools import combinations, islice
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


TKey = Tuple[int, ...]
DEFAULT_ROUTE_TYPES = (
    "explore_T",
    "fixed_T_refine",
    "local_search_A",
    "local_search_P",
    "exact_intensification",
    "random_immigrant",
    "other",
)


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def _safe_mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / float(len(values)))


def _hamming_distance(a: TKey, b: TKey) -> int:
    return sum(1 for x, y in zip(a, b) if int(x) != int(y))


def _t_hash(t_key: TKey) -> str:
    raw = ",".join(str(int(v)) for v in t_key).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def _selected_indices(t_key: TKey) -> List[int]:
    return [idx + 1 for idx, flag in enumerate(t_key) if int(flag) == 1]


def _bucket_key(indiv: Dict[str, Any]) -> TKey:
    return tuple(int(v) for v in indiv["chrom"][0])


class TLayerDiversityTracker:
    """Tracks per-generation T-layer diversity without affecting search."""

    def __init__(self, top_k: int = 5, pairwise_sample_limit: int = 4096):
        self.top_k = max(1, int(top_k))
        self.pairwise_sample_limit = max(1, int(pairwise_sample_limit))
        self.history: List[Dict[str, Any]] = []
        self.bucket_history: List[Dict[str, Any]] = []
        self.best_t_trajectory: List[Dict[str, Any]] = []
        self.dominant_t_trajectory: List[Dict[str, Any]] = []
        self.previous_unique_t_keys: set[TKey] = set()
        self.previous_best_t_key: Optional[TKey] = None
        self.previous_dominant_t_key: Optional[TKey] = None
        self.best_t_age: int = 0
        self.dominant_t_age: int = 0

    def record_generation(self, gen: int, population: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not population:
            snapshot = {
                "generation": int(gen),
                "gen": int(gen),
                "population_size": 0,
                "pop_size": 0,
                "num_feasible": 0,
                "best_primary_obj": None,
                "best_secondary_obj": None,
                "unique_t_count": 0,
                "unique_t": 0,
                "unique_t_ratio": 0.0,
                "unique_ratio": 0.0,
                "dominant_t_count": 0,
                "dominant_t_ratio": 0.0,
                "dominant_ratio": 0.0,
                "t_entropy": 0.0,
                "entropy": 0.0,
                "normalized_t_entropy": 0.0,
                "normalized_entropy": 0.0,
                "effective_t": 0.0,
                "mean_pairwise_t_hamming": 0.0,
                "min_pairwise_t_hamming": 0.0,
                "max_pairwise_t_hamming": 0.0,
                "mean_selected_tasks": 0.0,
                "mean_selected_targets": 0.0,
                "std_selected_tasks": 0.0,
                "dominant_t_selected_tasks": 0,
                "best_t_frequency": 0,
                "best_t_ratio": 0.0,
                "best_t_is_dominant": False,
                "new_t_entered_population_count": 0,
                "t_survived_from_previous_count": 0,
                "t_extinct_count": 0,
                "best_t_age": 0,
                "dominant_t_age": 0,
                "t_turnover_rate": 0.0,
            }
            self.history.append(snapshot)
            self.bucket_history.append({"generation": int(gen), "top_buckets": []})
            return snapshot

        t_keys = [_bucket_key(indiv) for indiv in population]
        n = len(t_keys)
        counts = Counter(t_keys)
        unique_t_count = len(counts)
        dominant_t_key, dominant_t_count = counts.most_common(1)[0]
        dominant_t_ratio = dominant_t_count / float(n)
        probs = [count / float(n) for count in counts.values()]
        t_entropy = -sum(p * math.log(p + 1e-12) for p in probs)
        normalized_t_entropy = t_entropy / math.log(unique_t_count) if unique_t_count > 1 else 0.0
        effective_t = math.exp(t_entropy) if unique_t_count > 0 else 0.0
        selected_counts = [sum(t_key) for t_key in t_keys]

        pairwise_distances: List[int] = []
        if n > 1:
            pair_iter = combinations(range(n), 2)
            for i, j in islice(pair_iter, self.pairwise_sample_limit):
                pairwise_distances.append(_hamming_distance(t_keys[i], t_keys[j]))
        mean_pairwise = _safe_mean(pairwise_distances)
        min_pairwise = float(min(pairwise_distances)) if pairwise_distances else 0.0
        max_pairwise = float(max(pairwise_distances)) if pairwise_distances else 0.0

        feasible_population = [indiv for indiv in population if bool(indiv.get("feasible", False))]
        best_indiv = population[0]
        best_t_key = _bucket_key(best_indiv)
        best_t_frequency = int(counts.get(best_t_key, 0))
        best_t_ratio = best_t_frequency / float(n)
        best_t_is_dominant = best_t_key == dominant_t_key

        current_unique_t_keys = set(counts.keys())
        new_t_count = len(current_unique_t_keys - self.previous_unique_t_keys)
        survived_count = len(current_unique_t_keys & self.previous_unique_t_keys)
        extinct_count = len(self.previous_unique_t_keys - current_unique_t_keys)

        if self.previous_best_t_key == best_t_key:
            self.best_t_age += 1
        else:
            self.best_t_age = 1
        if self.previous_dominant_t_key == dominant_t_key:
            self.dominant_t_age += 1
        else:
            self.dominant_t_age = 1

        top_buckets: List[Dict[str, Any]] = []
        for bucket_rank, (t_key, bucket_size) in enumerate(counts.most_common(self.top_k), start=1):
            bucket_members = [indiv for indiv in population if _bucket_key(indiv) == t_key]
            feasible_members = [indiv for indiv in bucket_members if bool(indiv.get("feasible", False))]
            primary_values = [
                float(indiv.get("primary_obj"))
                for indiv in bucket_members
                if _safe_float(indiv.get("primary_obj")) is not None
            ]
            representative = bucket_members[0]
            bucket_record = {
                "bucket_rank_by_size": int(bucket_rank),
                "bucket_size": int(bucket_size),
                "bucket_ratio": float(bucket_size / float(n)),
                "selected_task_count": int(sum(t_key)),
                "best_primary_obj_in_bucket": _safe_float(representative.get("primary_obj")),
                "best_secondary_obj_in_bucket": _safe_float(representative.get("secondary_obj")),
                "mean_primary_obj_in_bucket": _safe_mean(primary_values),
                "feasible_count_in_bucket": int(len(feasible_members)),
                "representative_T_hash": _t_hash(t_key),
                "representative_T_indices": _selected_indices(t_key),
                "representative_T": list(t_key),
            }
            top_buckets.append(bucket_record)

        snapshot = {
            "generation": int(gen),
            "gen": int(gen),
            "population_size": int(n),
            "pop_size": int(n),
            "num_feasible": int(len(feasible_population)),
            "best_primary_obj": _safe_float(best_indiv.get("primary_obj")),
            "best_secondary_obj": _safe_float(best_indiv.get("secondary_obj")),
            "unique_t_count": int(unique_t_count),
            "unique_t": int(unique_t_count),
            "unique_t_ratio": float(unique_t_count / float(n)),
            "unique_ratio": float(unique_t_count / float(n)),
            "dominant_t_count": int(dominant_t_count),
            "dominant_t_ratio": float(dominant_t_ratio),
            "dominant_ratio": float(dominant_t_ratio),
            "t_entropy": float(t_entropy),
            "entropy": float(t_entropy),
            "normalized_t_entropy": float(normalized_t_entropy),
            "normalized_entropy": float(normalized_t_entropy),
            "effective_t": float(effective_t),
            "mean_pairwise_t_hamming": float(mean_pairwise),
            "min_pairwise_t_hamming": float(min_pairwise),
            "max_pairwise_t_hamming": float(max_pairwise),
            "mean_selected_tasks": float(_safe_mean(selected_counts)),
            "mean_selected_targets": float(_safe_mean(selected_counts)),
            "std_selected_tasks": float(statistics.pstdev(selected_counts)) if len(selected_counts) > 1 else 0.0,
            "dominant_t_selected_tasks": int(sum(dominant_t_key)),
            "best_t_frequency": int(best_t_frequency),
            "best_t_ratio": float(best_t_ratio),
            "best_t_is_dominant": bool(best_t_is_dominant),
            "new_t_entered_population_count": int(new_t_count),
            "t_survived_from_previous_count": int(survived_count),
            "t_extinct_count": int(extinct_count),
            "best_t_age": int(self.best_t_age),
            "dominant_t_age": int(self.dominant_t_age),
            "t_turnover_rate": float(new_t_count / float(max(1, unique_t_count))),
            "best_t_hash": _t_hash(best_t_key),
            "dominant_t_hash": _t_hash(dominant_t_key),
        }
        self.history.append(snapshot)
        self.bucket_history.append({"generation": int(gen), "top_buckets": top_buckets})
        self.best_t_trajectory.append(
            {
                "generation": int(gen),
                "t_hash": _t_hash(best_t_key),
                "frequency": int(best_t_frequency),
                "ratio": float(best_t_ratio),
                "age": int(self.best_t_age),
                "selected_task_count": int(sum(best_t_key)),
                "selected_indices": _selected_indices(best_t_key),
                "T": list(best_t_key),
            }
        )
        self.dominant_t_trajectory.append(
            {
                "generation": int(gen),
                "t_hash": _t_hash(dominant_t_key),
                "count": int(dominant_t_count),
                "ratio": float(dominant_t_ratio),
                "age": int(self.dominant_t_age),
                "selected_task_count": int(sum(dominant_t_key)),
                "selected_indices": _selected_indices(dominant_t_key),
                "T": list(dominant_t_key),
            }
        )

        self.previous_unique_t_keys = current_unique_t_keys
        self.previous_best_t_key = best_t_key
        self.previous_dominant_t_key = dominant_t_key
        return snapshot

    def build_compact_summary(self) -> Dict[str, Any]:
        if not self.history:
            return {
                "initial_unique_t_count": 0,
                "final_unique_t_count": 0,
                "min_unique_t_count": 0,
                "max_dominant_t_ratio": 0.0,
                "mean_dominant_t_ratio": 0.0,
                "final_dominant_t_ratio": 0.0,
                "generation_first_dominant_ratio_above_0_5": None,
                "generation_first_dominant_ratio_above_0_8": None,
                "generation_first_dominant_ratio_above_0_9": None,
                "mean_t_entropy": 0.0,
                "final_t_entropy": 0.0,
                "mean_pairwise_t_hamming": 0.0,
                "final_pairwise_t_hamming": 0.0,
                "best_t_final_ratio": 0.0,
                "best_t_age_final": 0,
            }

        def _first_gen_over(field: str, threshold: float) -> Optional[int]:
            for item in self.history:
                if float(item.get(field, 0.0)) >= threshold:
                    return int(item["generation"])
            return None

        return {
            "initial_unique_t_count": int(self.history[0]["unique_t_count"]),
            "final_unique_t_count": int(self.history[-1]["unique_t_count"]),
            "min_unique_t_count": int(min(item["unique_t_count"] for item in self.history)),
            "max_dominant_t_ratio": float(max(item["dominant_t_ratio"] for item in self.history)),
            "mean_dominant_t_ratio": float(_safe_mean([float(item["dominant_t_ratio"]) for item in self.history])),
            "final_dominant_t_ratio": float(self.history[-1]["dominant_t_ratio"]),
            "generation_first_dominant_ratio_above_0_5": _first_gen_over("dominant_t_ratio", 0.5),
            "generation_first_dominant_ratio_above_0_8": _first_gen_over("dominant_t_ratio", 0.8),
            "generation_first_dominant_ratio_above_0_9": _first_gen_over("dominant_t_ratio", 0.9),
            "mean_t_entropy": float(_safe_mean([float(item["t_entropy"]) for item in self.history])),
            "final_t_entropy": float(self.history[-1]["t_entropy"]),
            "mean_pairwise_t_hamming": float(
                _safe_mean([float(item["mean_pairwise_t_hamming"]) for item in self.history])
            ),
            "final_pairwise_t_hamming": float(self.history[-1]["mean_pairwise_t_hamming"]),
            "best_t_final_ratio": float(self.history[-1]["best_t_ratio"]),
            "best_t_age_final": int(self.history[-1]["best_t_age"]),
        }

    def write_artifacts(
        self,
        output_dir: Path,
        run_id: Optional[str],
        run_config: Dict[str, Any],
        final_summary: Dict[str, Any],
        extra_payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        output_dir.mkdir(parents=True, exist_ok=True)
        resolved_run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")

        csv_path = output_dir / f"t_diversity_history_{resolved_run_id}.csv"
        json_path = output_dir / f"t_diversity_details_{resolved_run_id}.json"

        if self.history:
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(self.history[0].keys()))
                writer.writeheader()
                writer.writerows(self.history)

        payload = {
            "run_id": resolved_run_id,
            "run_config": run_config,
            "generation_history": self.history,
            "top_t_buckets_by_generation": self.bucket_history,
            "best_t_trajectory": self.best_t_trajectory,
            "dominant_t_trajectory": self.dominant_t_trajectory,
            "final_summary": final_summary,
        }
        if isinstance(extra_payload, dict):
            payload.update(extra_payload)
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "t_diversity_history_csv": str(csv_path),
            "t_diversity_details_json": str(json_path),
        }


class TRouteContributionTracker:
    """Tracks core route contribution diagnostics per generation."""

    def __init__(self, route_types: Sequence[str] = DEFAULT_ROUTE_TYPES):
        self.route_types = tuple(route_types)
        self.history_rows: List[Dict[str, Any]] = []
        self.per_generation: List[Dict[str, Any]] = []
        self._current_gen: Optional[int] = None
        self._baseline_t_keys: set[TKey] = set()
        self._generated_new_t_keys: Dict[str, set[TKey]] = {}
        self._route_stats: Dict[str, Dict[str, Any]] = {}

    def start_generation(self, gen: int, population: Sequence[Dict[str, Any]]) -> None:
        self._current_gen = int(gen)
        self._baseline_t_keys = {_bucket_key(indiv) for indiv in population}
        self._generated_new_t_keys = {route: set() for route in self.route_types}
        self._route_stats = {}
        for route in self.route_types:
            self._ensure_route(route)

    def _ensure_route(self, route: str) -> Dict[str, Any]:
        if route not in self._route_stats:
            self._route_stats[route] = {
                "generation": int(self._current_gen or 0),
                "route_type": route,
                "attempted_count": 0,
                "generated_count": 0,
                "feasible_count": 0,
                "accepted_into_population_count": 0,
                "incumbent_improvement_count": 0,
                "new_T_count": 0,
                "mean_primary_obj": 0.0,
                "best_primary_obj": None,
                "_primary_values": [],
            }
        return self._route_stats[route]

    def record_attempt(self, route: str, count: int = 1) -> None:
        stats = self._ensure_route(route)
        stats["attempted_count"] += int(count)

    def record_generated(self, route: str, wrapper: Optional[Dict[str, Any]]) -> None:
        if wrapper is None:
            return
        stats = self._ensure_route(route)
        stats["generated_count"] += 1
        if bool(wrapper.get("feasible", False)):
            stats["feasible_count"] += 1
        primary = _safe_float(wrapper.get("primary_obj"))
        if primary is not None:
            stats["_primary_values"].append(primary)
            if stats["best_primary_obj"] is None or primary > float(stats["best_primary_obj"]):
                stats["best_primary_obj"] = primary
        t_key = _bucket_key(wrapper)
        route_new_t = self._generated_new_t_keys.setdefault(route, set())
        if t_key not in self._baseline_t_keys and t_key not in route_new_t:
            route_new_t.add(t_key)
            stats["new_T_count"] += 1

    def record_survivors(self, gen: int, population: Sequence[Dict[str, Any]]) -> None:
        for indiv in population:
            if int(indiv.get("origin_generation", -1)) != int(gen):
                continue
            route = str(indiv.get("origin_route", "other"))
            stats = self._ensure_route(route)
            stats["accepted_into_population_count"] += 1

    def record_incumbent_improvement(self, route: Optional[str]) -> None:
        if not route:
            return
        stats = self._ensure_route(str(route))
        stats["incumbent_improvement_count"] += 1

    def finish_generation(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        per_gen = {"generation": int(self._current_gen or 0), "routes": []}
        for route in self.route_types:
            stats = self._ensure_route(route)
            primary_values = list(stats.pop("_primary_values", []))
            stats["mean_primary_obj"] = _safe_mean(primary_values)
            row = dict(stats)
            rows.append(row)
            per_gen["routes"].append(dict(row))
        self.history_rows.extend(rows)
        self.per_generation.append(per_gen)
        self._current_gen = None
        return rows

    def write_csv(self, output_dir: Path, run_id: Optional[str]) -> Dict[str, str]:
        output_dir.mkdir(parents=True, exist_ok=True)
        resolved_run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = output_dir / f"t_route_contribution_{resolved_run_id}.csv"
        if self.history_rows:
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(self.history_rows[0].keys()))
                writer.writeheader()
                writer.writerows(self.history_rows)
        return {"t_route_contribution_csv": str(csv_path)}
