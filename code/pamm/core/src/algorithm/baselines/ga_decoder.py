"""GA+Decoder baseline wrapper.

GA+Decoder reuses the Basic-MA/PAMM evolutionary path and disables only the
post-selection local search. The decoder, initialization, genetic operators,
replacement logic, and disabled PAMM-specific modules are inherited unchanged.
"""

from __future__ import annotations

from typing import Any, Dict

from src.algorithm.memetic_main import MemeticAlgorithm


GA_DECODER_MODULE_FLAGS = {
    "local_search": False,
    "neutral_filter": False,
    "fixed_T_refinement": False,
    "restricted_milp": False,
}


class GADecoderAlgorithm(MemeticAlgorithm):
    """GA+Decoder baseline implemented as Basic-MA with local search off."""

    def __init__(self, data: Dict[str, Any], params: Dict[str, Any]):
        ga_params = dict(params)
        ga_params["method"] = "ga_decoder"
        ga_params["basic_ma"] = True
        ga_params["ga_decoder"] = True
        ga_params["algorithm_name"] = "GA+Decoder"
        ga_params["termination_mode"] = "generation"

        ga_params["neutral_filter_enabled"] = False
        ga_params["fixed_t_refinement_enabled"] = False
        ga_params["restricted_milp_enabled"] = False
        ga_params["exact_intensify_every"] = 0
        ga_params["exact_max_candidates_per_call"] = 0
        ga_params["quality_early_stop_enabled"] = False

        ga_params["enable_local_search"] = False
        ga_params["enable_p_local_search"] = False
        ga_params["enable_a_local_search"] = False
        ga_params["enable_relay_consolidation"] = False
        ga_params["ls_enable_p"] = False
        ga_params["ls_enable_a"] = False
        ga_params["ls_enable_relay"] = False

        super().__init__(data, ga_params)
