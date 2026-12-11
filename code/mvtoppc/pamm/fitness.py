"""Structured reward evaluation and infeasible search guidance for mvTOPpc."""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from .decode import translate_encoding


@dataclass(frozen=True)
class EvaluatedChromosome:
    chrom: Any
    feasible: bool
    primary_obj: Optional[int]
    secondary_obj: Optional[float]
    rank_key: Tuple[Any, ...]
    decode_result: Dict[str, Any]
    violation_type: Optional[str]
    violation_value: float
    fitness: float


def dominates(eval_a, eval_b):
    """Return whether A is strictly preferred by the search."""
    return eval_a.rank_key > eval_b.rank_key


def evaluate_chromosome(chrom, data, flight_time_matrix=None, H=None, decode_result=None):
    """Rank feasible solutions by full-customer reward and guide infeasible repair."""
    decoded = decode_result if decode_result is not None else translate_encoding(chrom, data)
    violation = decoded["violation"]
    if decoded["is_feasible"]:
        reward = sum(r for r, selected in zip(data["target_rewards"], chrom[0]) if selected)
        return EvaluatedChromosome(chrom, True, reward, None, (1, reward), decoded, None, 0.0, float(reward))

    kind = violation["type"]
    severity = violation["value"]
    if kind in {"ENCODING", "CAPABILITY"}:
        key = (0, 0, -severity)
    else:
        key = (0, 1, -severity)
    return EvaluatedChromosome(chrom, False, None, None, key, decoded, kind, severity, -severity)
