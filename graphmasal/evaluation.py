from __future__ import annotations

import math
from statistics import mean, stdev
from typing import Iterable, Mapping

from .knowledge_graph import KnowledgeGraph
from .msms import LearningPlan


def precision_recall_f1(predicted: Iterable[str], truth: Iterable[str]) -> tuple[float, float, float]:
    predicted_set = set(predicted)
    truth_set = set(truth)
    tp = len(predicted_set & truth_set)
    precision = tp / len(predicted_set) if predicted_set else 0.0
    recall = tp / len(truth_set) if truth_set else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def coverage(plan: LearningPlan, weak_concepts: Iterable[str]) -> float:
    weak = set(weak_concepts)
    if not weak:
        return 1.0
    return len(plan.covered_concepts() & weak) / len(weak)


def unique_learning_concepts(plan: LearningPlan, sources: Iterable[str] | None = None) -> set[str]:
    source_set = set(sources or [])
    return plan.covered_concepts() - source_set


def total_cognitive_cost(
    kg: KnowledgeGraph,
    plan: LearningPlan,
    mastery: Mapping[str, float],
    sources: Iterable[str] | None = None,
    novelty_weight: float = 0.5,
    difficulty_weight: float = 0.3,
    fanout_weight: float = 0.2,
) -> float:
    cost = kg.node_cost_function(
        mastery=mastery,
        novelty_weight=novelty_weight,
        difficulty_weight=difficulty_weight,
        fanout_weight=fanout_weight,
    )
    return sum(cost(node) for node in unique_learning_concepts(plan, sources=sources))


def mean_ci95(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return values[0], 0.0
    return mean(values), 1.96 * stdev(values) / math.sqrt(len(values))
