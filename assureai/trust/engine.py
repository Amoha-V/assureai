"""
AssureAI Trust Scoring Engine
------------------------------
Aggregates multiple JudgeScores into a unified TrustScore.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from ..core.types import JudgeScore, TrustScore


class WeightedAverageTrustScorer:
    """
    Default scorer: weighted average of judge scores,
    optionally penalised by low confidence.
    """

    def __init__(self, penalize_low_confidence: bool = True):
        self._penalize = penalize_low_confidence

    def compute(
        self,
        scores: List[JudgeScore],
        weights: Dict[str, float],
    ) -> TrustScore:
        if not scores:
            return TrustScore(overall=0.0, weighted=True)

        total_weight = 0.0
        weighted_sum = 0.0
        breakdown: Dict[str, float] = {}

        for js in scores:
            w = weights.get(js.judge_id, 1.0)
            effective_score = js.score
            if self._penalize:
                # Dampen score when the judge is uncertain
                effective_score = js.score * (0.5 + 0.5 * js.confidence)
            weighted_sum += effective_score * w
            total_weight += w
            breakdown[js.dimension] = round(js.score, 4)

        overall = weighted_sum / total_weight if total_weight > 0 else 0.0
        return TrustScore(
            overall=round(max(0.0, min(1.0, overall)), 4),
            breakdown=breakdown,
            weighted=True,
            metadata={"total_judges": len(scores), "total_weight": round(total_weight, 4)},
        )


class MinimumTrustScorer:
    """
    Conservative scorer: overall score = minimum individual judge score.
    Useful for safety-critical applications.
    """

    def compute(self, scores: List[JudgeScore], weights: Dict[str, float]) -> TrustScore:
        if not scores:
            return TrustScore(overall=0.0, weighted=False)
        min_score = min(js.score for js in scores)
        breakdown = {js.dimension: round(js.score, 4) for js in scores}
        return TrustScore(overall=round(min_score, 4), breakdown=breakdown, weighted=False)


class GeometricMeanTrustScorer:
    """
    Geometric mean — rewards consistency across all dimensions.
    A single very low score drags the overall down significantly.
    """

    def compute(self, scores: List[JudgeScore], weights: Dict[str, float]) -> TrustScore:
        if not scores:
            return TrustScore(overall=0.0, weighted=False)
        import math
        product = 1.0
        for js in scores:
            product *= max(js.score, 1e-9)
        geo_mean = product ** (1.0 / len(scores))
        breakdown = {js.dimension: round(js.score, 4) for js in scores}
        return TrustScore(overall=round(geo_mean, 4), breakdown=breakdown, weighted=False)


# Default
DefaultTrustScorer = WeightedAverageTrustScorer
