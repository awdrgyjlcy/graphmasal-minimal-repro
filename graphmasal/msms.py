from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import networkx as nx

from .knowledge_graph import KnowledgeGraph


@dataclass(frozen=True)
class LearningPlan:
    """Composite plan: prerequisite paths plus standalone concepts."""

    paths: tuple[tuple[str, ...], ...]
    independent: frozenset[str]

    def path_nodes(self) -> set[str]:
        nodes: set[str] = set()
        for path in self.paths:
            nodes.update(path)
        return nodes

    def covered_concepts(self) -> set[str]:
        return self.path_nodes() | set(self.independent)

    def as_dict(self) -> dict[str, object]:
        return {
            "paths": [list(path) for path in self.paths],
            "independent": sorted(self.independent),
        }


@dataclass(frozen=True)
class PathCandidate:
    path: tuple[str, ...]
    covers: frozenset[str]


class MSMSPlanner:
    """Multi-source multi-sink planner with greedy set-cover selection."""

    def __init__(
        self,
        max_path_len: int = 10,
        k_per_pair: int = 3,
        novelty_weight: float = 0.5,
        difficulty_weight: float = 0.3,
        fanout_weight: float = 0.2,
    ) -> None:
        self.max_path_len = int(max_path_len)
        self.k_per_pair = int(k_per_pair)
        self.novelty_weight = float(novelty_weight)
        self.difficulty_weight = float(difficulty_weight)
        self.fanout_weight = float(fanout_weight)

    def plan(
        self,
        kg: KnowledgeGraph,
        sources: Iterable[str],
        weak_concepts: Iterable[str],
        mastery: Mapping[str, float] | None = None,
    ) -> LearningPlan:
        graph_nodes = set(kg.graph.nodes)
        source_set = set(sources) & graph_nodes
        weak_set = set(weak_concepts) & graph_nodes

        if not weak_set:
            return LearningPlan(paths=(), independent=frozenset())
        if not source_set:
            return LearningPlan(paths=(), independent=frozenset(weak_set))

        reachable: set[str] = set()
        for source in source_set:
            if source in kg.graph:
                reachable.update(nx.descendants(kg.graph, source))
                reachable.add(source)

        independent = weak_set - reachable
        dependent = weak_set & reachable

        candidates = self._candidate_paths(kg, source_set, dependent, mastery or {})
        selected, uncovered = self._greedy_cover(kg, candidates, dependent, source_set, mastery or {})
        independent.update(uncovered)
        return LearningPlan(paths=tuple(selected), independent=frozenset(independent))

    def _candidate_paths(
        self,
        kg: KnowledgeGraph,
        sources: set[str],
        dependent: set[str],
        mastery: Mapping[str, float],
    ) -> list[PathCandidate]:
        if not dependent:
            return []

        weight = kg.edge_weight_function(
            mastery=mastery,
            novelty_weight=self.novelty_weight,
            difficulty_weight=self.difficulty_weight,
            fanout_weight=self.fanout_weight,
        )
        if self.k_per_pair <= 1:
            return self._single_best_paths(kg, sources, dependent, weight)

        seen: set[tuple[str, ...]] = set()
        candidates: list[PathCandidate] = []
        for source in sorted(sources):
            for sink in sorted(dependent):
                for path in self._k_shortest_paths(kg.graph, source, sink, weight):
                    path_tuple = tuple(path)
                    if path_tuple in seen:
                        continue
                    covers = frozenset(node for node in path_tuple if node in dependent)
                    if covers:
                        seen.add(path_tuple)
                        candidates.append(PathCandidate(path=path_tuple, covers=covers))
        return candidates

    def _single_best_paths(
        self,
        kg: KnowledgeGraph,
        sources: set[str],
        dependent: set[str],
        weight,
    ) -> list[PathCandidate]:
        try:
            paths = nx.multi_source_dijkstra_path(kg.graph, sorted(sources), weight=weight)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

        candidates: list[PathCandidate] = []
        seen: set[tuple[str, ...]] = set()
        for sink in sorted(dependent):
            path = paths.get(sink)
            if not path or len(path) - 1 > self.max_path_len:
                continue
            path_tuple = tuple(path)
            if path_tuple in seen:
                continue
            covers = frozenset(node for node in path_tuple if node in dependent)
            if covers:
                seen.add(path_tuple)
                candidates.append(PathCandidate(path=path_tuple, covers=covers))
        return candidates

    def _k_shortest_paths(
        self,
        graph: nx.DiGraph,
        source: str,
        sink: str,
        weight,
    ) -> list[list[str]]:
        if self.k_per_pair <= 1:
            try:
                path = nx.dijkstra_path(graph, source, sink, weight=weight)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                return []
            if len(path) - 1 <= self.max_path_len:
                return [path]
            return []

        try:
            generator = nx.shortest_simple_paths(graph, source, sink, weight=weight)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

        paths: list[list[str]] = []
        try:
            for path in generator:
                if len(path) - 1 <= self.max_path_len:
                    paths.append(path)
                if len(paths) >= self.k_per_pair:
                    break
                if len(path) - 1 > self.max_path_len and len(paths) == 0:
                    break
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return paths
        return paths

    def _greedy_cover(
        self,
        kg: KnowledgeGraph,
        candidates: list[PathCandidate],
        universe: set[str],
        sources: set[str],
        mastery: Mapping[str, float],
    ) -> tuple[list[tuple[str, ...]], set[str]]:
        node_cost = kg.node_cost_function(
            mastery=mastery,
            novelty_weight=self.novelty_weight,
            difficulty_weight=self.difficulty_weight,
            fanout_weight=self.fanout_weight,
        )
        uncovered = set(universe)
        selected: list[tuple[str, ...]] = []
        selected_nodes: set[str] = set(sources)

        while uncovered:
            best: PathCandidate | None = None
            best_score = float("inf")
            best_new_cover: set[str] = set()
            for candidate in candidates:
                new_cover = set(candidate.covers) & uncovered
                if not new_cover:
                    continue
                new_nodes = set(candidate.path) - selected_nodes - sources
                marginal_cost = sum(node_cost(node) for node in new_nodes)
                score = marginal_cost / max(1, len(new_cover))
                tie_breaker = (len(candidate.path), candidate.path)
                if score < best_score - 1e-12:
                    best = candidate
                    best_score = score
                    best_new_cover = new_cover
                    best_tie_breaker = tie_breaker
                elif abs(score - best_score) <= 1e-12 and best is not None:
                    if tie_breaker < best_tie_breaker:
                        best = candidate
                        best_new_cover = new_cover
                        best_tie_breaker = tie_breaker

            if best is None:
                break
            selected.append(best.path)
            selected_nodes.update(best.path)
            uncovered.difference_update(best_new_cover)

        return selected, uncovered
