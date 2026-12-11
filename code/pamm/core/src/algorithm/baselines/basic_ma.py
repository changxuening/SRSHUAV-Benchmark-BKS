"""Basic-MA baseline wrapper.

Basic-MA reuses the PAMM evolutionary code and switches off only the
paper-specific modules required by the baseline definition:
neutral filtering, fixed-T offspring refinement, and restricted MILP
intensification.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Tuple

from src.algorithm.memetic_main import MemeticAlgorithm
from src.algorithm.p_projection import build_p_projection

Chromosome = Tuple[List[int], List[int], List[int]]


BASIC_MA_MODULE_FLAGS = {
    "local_search": True,
    "neutral_filter": False,
    "fixed_T_refinement": False,
    "restricted_milp": False,
}


class BasicMAMemeticAlgorithm(MemeticAlgorithm):
    """Basic memetic baseline implemented as a guarded PAMM configuration."""

    def __init__(self, data: Dict[str, Any], params: Dict[str, Any]):
        basic_params = dict(params)
        basic_params["method"] = "basic_ma"
        basic_params["basic_ma"] = True
        basic_params["algorithm_name"] = "Basic-MA"
        basic_params["termination_mode"] = "generation"

        basic_params["neutral_filter_enabled"] = False
        basic_params["fixed_t_refinement_enabled"] = False
        basic_params["restricted_milp_enabled"] = False
        basic_params["exact_intensify_every"] = 0
        basic_params["exact_max_candidates_per_call"] = 0
        basic_params["quality_early_stop_enabled"] = False

        basic_params["enable_local_search"] = True
        basic_params["enable_p_local_search"] = True
        basic_params["enable_a_local_search"] = True
        basic_params["ls_enable_p"] = True
        basic_params["ls_enable_a"] = True

        super().__init__(data, basic_params)


def _project_routes_from_decode_result(decode_result: Dict[str, Any], num_uav: int) -> Dict[int, List[int]]:
    schedule = decode_result.get("schedule_details") if isinstance(decode_result, dict) else None
    paths = schedule.get("uav_paths") if isinstance(schedule, dict) else None
    if not isinstance(paths, dict):
        return {}

    routes = {uav_id: [] for uav_id in range(1, num_uav + 1)}
    for raw_uav, raw_route in paths.items():
        try:
            uav_id = int(raw_uav) + 1
            routes[uav_id] = [int(task_idx) for task_idx in raw_route]
        except Exception:
            return {}
    return routes


def _project_routes_from_chromosome(chrom: Chromosome, helper: Any, num_uav: int) -> Dict[int, List[int]]:
    projection = build_p_projection(chrom, helper)
    routes = {uav_id: [] for uav_id in range(1, num_uav + 1)}
    if projection is None:
        return routes
    for pos, uav_id in enumerate(projection.pos_uav):
        routes.setdefault(int(uav_id), []).append(int(projection.pos_global_task[pos]))
    return routes


def canonical_basic_ma_solution_id(
    chrom: Chromosome,
    helper: Any,
    data: Dict[str, Any],
    decode_result: Dict[str, Any],
) -> str:
    """Hash canonical (T, A, per-UAV projected route sequences).

    The canonicalization intentionally excludes raw P. It uses decoded per-UAV
    route sequences when available and falls back to the occurrence projection
    induced by (T, A, P). Thus two phenotype-equivalent P strings that induce
    identical UAV-level task orders receive the same solution id.
    """
    num_uav = len(data.get("uav_costs", []))
    routes = _project_routes_from_decode_result(decode_result, num_uav=num_uav)
    if not routes:
        routes = _project_routes_from_chromosome(chrom, helper, num_uav=num_uav)

    payload = {
        "T": [int(v) for v in chrom[0]],
        "A": [int(v) for v in chrom[1]],
        "routes_by_uav": [
            [int(task_idx) for task_idx in routes.get(uav_id, [])]
            for uav_id in range(1, num_uav + 1)
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()
