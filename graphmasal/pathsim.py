from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .msms import LearningPlan


def jaccard(left: set[Any], right: set[Any]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def levenshtein(left: Sequence[Any], right: Sequence[Any]) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous = list(range(len(right) + 1))
    for i, item_left in enumerate(left, start=1):
        current = [i]
        for j, item_right in enumerate(right, start=1):
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            substitution = previous[j - 1] + (0 if item_left == item_right else 1)
            current.append(min(insertion, deletion, substitution))
        previous = current
    return previous[-1]


def sequence_similarity(left: Sequence[Any], right: Sequence[Any]) -> float:
    if not left and not right:
        return 1.0
    denom = max(len(left), len(right), 1)
    return 1.0 - levenshtein(left, right) / denom


def edge_set(path: Sequence[str]) -> set[tuple[str, str]]:
    return set(zip(path, path[1:]))


def compute_path_sim(
    left: Sequence[str],
    right: Sequence[str],
    node_weight: float = 1.0 / 3.0,
    edge_weight: float = 1.0 / 3.0,
    sequence_weight: float = 1.0 / 3.0,
) -> float:
    total = node_weight + edge_weight + sequence_weight
    if total <= 0:
        raise ValueError("Path similarity weights must sum to a positive value.")
    return (
        node_weight * jaccard(set(left), set(right))
        + edge_weight * jaccard(edge_set(left), edge_set(right))
        + sequence_weight * sequence_similarity(left, right)
    ) / total


def pathset_similarity(left_paths: Sequence[Sequence[str]], right_paths: Sequence[Sequence[str]]) -> float:
    if not left_paths and not right_paths:
        return 1.0
    if not left_paths or not right_paths:
        return 0.0

    matrix = [
        [compute_path_sim(left, right) for right in right_paths]
        for left in left_paths
    ]
    left_to_right = sum(max(row) for row in matrix) / len(left_paths)
    right_to_left = sum(max(matrix[i][j] for i in range(len(left_paths))) for j in range(len(right_paths)))
    right_to_left /= len(right_paths)
    return (left_to_right + right_to_left) / 2.0


def pathsim(
    plan_a: LearningPlan,
    plan_b: LearningPlan,
    path_weight: float = 0.8,
    independent_weight: float = 0.2,
) -> float:
    """Topology-aware hybrid plan similarity from the GraphMASAL paper."""

    total = path_weight + independent_weight
    if total <= 0:
        raise ValueError("PathSim weights must sum to a positive value.")
    path_score = pathset_similarity(plan_a.paths, plan_b.paths)
    independent_score = jaccard(set(plan_a.independent), set(plan_b.independent))
    return (path_weight * path_score + independent_weight * independent_score) / total
