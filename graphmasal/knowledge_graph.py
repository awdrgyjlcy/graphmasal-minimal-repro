from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

import networkx as nx


@dataclass(frozen=True)
class Concept:
    """A concept node in the prerequisite graph."""

    concept_id: str
    name: str
    difficulty: float = 0.5
    description: str = ""


class KnowledgeGraph:
    """Directed prerequisite graph used by the GraphMASAL reproduction.

    Edges follow the paper's prerequisite direction: ``u -> v`` means concept
    ``u`` is a prerequisite for concept ``v``.
    """

    def __init__(self) -> None:
        self.graph = nx.DiGraph()

    def add_concept(
        self,
        concept_id: str,
        name: str | None = None,
        difficulty: float = 0.5,
        description: str = "",
    ) -> None:
        difficulty = min(1.0, max(0.0, float(difficulty)))
        self.graph.add_node(
            concept_id,
            name=name or concept_id,
            difficulty=difficulty,
            description=description,
        )

    def add_prerequisite(self, prerequisite: str, concept: str) -> None:
        if prerequisite not in self.graph:
            self.add_concept(prerequisite)
        if concept not in self.graph:
            self.add_concept(concept)
        self.graph.add_edge(prerequisite, concept, relation="IS_PREREQUISITE_FOR")

    def concepts(self) -> list[str]:
        return list(self.graph.nodes)

    def concept(self, concept_id: str) -> Concept:
        data = self.graph.nodes[concept_id]
        return Concept(
            concept_id=concept_id,
            name=str(data.get("name", concept_id)),
            difficulty=float(data.get("difficulty", 0.5)),
            description=str(data.get("description", "")),
        )

    def predecessors(self, concept_id: str) -> set[str]:
        return set(self.graph.predecessors(concept_id))

    def successors(self, concept_id: str) -> set[str]:
        return set(self.graph.successors(concept_id))

    def normalized_fanout(self, concept_id: str) -> float:
        max_out = max((self.graph.out_degree(node) for node in self.graph.nodes), default=1)
        if max_out <= 0:
            return 0.0
        return float(self.graph.out_degree(concept_id)) / float(max_out)

    def node_cost_function(
        self,
        mastery: Mapping[str, float] | None = None,
        novelty_weight: float = 0.5,
        difficulty_weight: float = 0.3,
        fanout_weight: float = 0.2,
    ) -> Callable[[str], float]:
        """Return the paper-inspired cognitive cost function.

        c(v) = w1 * (1 - mastery(v)) + w2 * difficulty(v) + w3 * fanout(v)
        """

        mastery = mastery or {}

        def cost(node: str) -> float:
            node_data = self.graph.nodes[node]
            node_mastery = min(1.0, max(0.0, float(mastery.get(node, 0.0))))
            difficulty = min(1.0, max(0.0, float(node_data.get("difficulty", 0.5))))
            fanout = self.normalized_fanout(node)
            return (
                novelty_weight * (1.0 - node_mastery)
                + difficulty_weight * difficulty
                + fanout_weight * fanout
            )

        return cost

    def edge_weight_function(
        self,
        mastery: Mapping[str, float] | None = None,
        novelty_weight: float = 0.5,
        difficulty_weight: float = 0.3,
        fanout_weight: float = 0.2,
    ) -> Callable[[str, str, Mapping[str, object]], float]:
        node_cost = self.node_cost_function(
            mastery=mastery,
            novelty_weight=novelty_weight,
            difficulty_weight=difficulty_weight,
            fanout_weight=fanout_weight,
        )

        def weight(_: str, target: str, __: Mapping[str, object]) -> float:
            return max(1e-9, node_cost(target))

        return weight

    def depths(self) -> dict[str, int]:
        """Return prerequisite depth per node.

        The synthetic graphs are DAGs. For non-DAG user graphs, this falls back
        to shortest distance from zero-indegree nodes.
        """

        if not self.graph.nodes:
            return {}
        if nx.is_directed_acyclic_graph(self.graph):
            depth: dict[str, int] = {node: 0 for node in self.graph.nodes}
            for node in nx.topological_sort(self.graph):
                for child in self.graph.successors(node):
                    depth[child] = max(depth.get(child, 0), depth[node] + 1)
            return depth

        roots = [node for node in self.graph.nodes if self.graph.in_degree(node) == 0]
        if not roots:
            roots = [next(iter(self.graph.nodes))]
        depth = {node: 10**9 for node in self.graph.nodes}
        for root in roots:
            lengths = nx.single_source_shortest_path_length(self.graph, root)
            for node, dist in lengths.items():
                depth[node] = min(depth[node], int(dist))
        return {node: (0 if value == 10**9 else value) for node, value in depth.items()}

    def induced_copy(self, nodes: Iterable[str]) -> "KnowledgeGraph":
        sub = KnowledgeGraph()
        node_set = set(nodes)
        for node in node_set:
            if node in self.graph:
                data = self.graph.nodes[node]
                sub.add_concept(
                    node,
                    name=str(data.get("name", node)),
                    difficulty=float(data.get("difficulty", 0.5)),
                    description=str(data.get("description", "")),
                )
        for u, v in self.graph.edges:
            if u in node_set and v in node_set:
                sub.add_prerequisite(u, v)
        return sub
