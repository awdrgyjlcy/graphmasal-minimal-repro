from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np

from .knowledge_graph import KnowledgeGraph
from .msms import LearningPlan, MSMSPlanner
from .synthetic import Attempt


@dataclass(frozen=True)
class Diagnosis:
    sources: frozenset[str]
    weak_concepts: frozenset[str]
    mastery: Mapping[str, float]


class RetrievalGrounder:
    """Small local substitute for GraphMASAL's neural concept grounding."""

    def __init__(self, kg: KnowledgeGraph) -> None:
        self.kg = kg
        self.concepts = kg.concepts()
        self.docs = [
            f"{kg.concept(cid).name} {kg.concept(cid).description}"
            for cid in self.concepts
        ]
        self._vectorizer = None
        self._matrix = None
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            self._matrix = self._vectorizer.fit_transform(self.docs)
        except Exception:
            self._vectorizer = None
            self._matrix = None

    def retrieve(self, text: str, k: int = 6) -> list[str]:
        if self._vectorizer is not None and self._matrix is not None:
            query = self._vectorizer.transform([text])
            scores = (self._matrix @ query.T).toarray().ravel()
            order = np.argsort(-scores)
            return [self.concepts[idx] for idx in order[:k] if scores[idx] > 0]

        text_lower = text.lower()
        scored: list[tuple[int, str]] = []
        for cid in self.concepts:
            concept = self.kg.concept(cid)
            tokens = set(concept.name.lower().split()) | set(concept.description.lower().split())
            score = sum(1 for token in tokens if token in text_lower)
            if score:
                scored.append((score, cid))
        scored.sort(reverse=True)
        return [cid for _, cid in scored[:k]]


class DiagnoserAgent:
    """Stateful learner model update from visible attempts."""

    def __init__(
        self,
        kg: KnowledgeGraph,
        retrieval_top_k: int = 6,
        correct_gain: float = 0.10,
        incorrect_penalty: float = 0.22,
        source_threshold: float = 0.68,
        weak_threshold: float = 0.52,
        max_weak_concepts: int = 12,
    ) -> None:
        self.kg = kg
        self.grounder = RetrievalGrounder(kg)
        self.retrieval_top_k = retrieval_top_k
        self.correct_gain = correct_gain
        self.incorrect_penalty = incorrect_penalty
        self.source_threshold = source_threshold
        self.weak_threshold = weak_threshold
        self.max_weak_concepts = max_weak_concepts

    def diagnose(
        self,
        attempts: Iterable[Attempt],
        initial_mastery: Mapping[str, float],
        blind: bool = True,
    ) -> Diagnosis:
        mastery = {cid: float(initial_mastery.get(cid, 0.0)) for cid in self.kg.concepts()}
        weak_votes: dict[str, float] = {}

        for attempt in attempts:
            if blind:
                concepts = self.grounder.retrieve(attempt.exercise.text, k=self.retrieval_top_k)
            else:
                concepts = list(attempt.exercise.linked_concepts)
            if not concepts:
                continue

            for cid in concepts:
                if attempt.correct:
                    mastery[cid] = min(1.0, mastery[cid] + self.correct_gain * (1.0 - mastery[cid]))
                else:
                    mastery[cid] = max(0.0, mastery[cid] * (1.0 - self.incorrect_penalty))
                    weak_votes[cid] = weak_votes.get(cid, 0.0) + 1.0
                    for prereq in self.kg.predecessors(cid):
                        mastery[prereq] = max(0.0, mastery[prereq] * (1.0 - self.incorrect_penalty * 0.35))
                        weak_votes[prereq] = weak_votes.get(prereq, 0.0) + 0.35

        sources = {cid for cid, value in mastery.items() if value >= self.source_threshold}
        weak = {
            cid
            for cid, value in mastery.items()
            if value <= self.weak_threshold and weak_votes.get(cid, 0.0) > 0
        }
        if len(sources) < 5:
            sources = set(sorted(mastery, key=lambda cid: mastery[cid], reverse=True)[:5])
        if len(weak) < 3:
            ranked_votes = sorted(weak_votes, key=lambda cid: (weak_votes[cid], -mastery[cid]), reverse=True)
            weak.update(ranked_votes[: 3 - len(weak)])
        if len(weak) < 3:
            weak.update(sorted(mastery, key=lambda cid: mastery[cid])[: 3 - len(weak)])
        if self.max_weak_concepts > 0 and len(weak) > self.max_weak_concepts:
            weak = set(
                sorted(
                    weak,
                    key=lambda cid: (
                        weak_votes.get(cid, 0.0),
                        1.0 - mastery[cid],
                        len(self.kg.predecessors(cid)),
                    ),
                    reverse=True,
                )[: self.max_weak_concepts]
            )

        return Diagnosis(sources=frozenset(sources), weak_concepts=frozenset(weak), mastery=mastery)


class PlannerAgent:
    def __init__(self, planner: MSMSPlanner | None = None) -> None:
        self.planner = planner or MSMSPlanner()

    def plan(self, kg: KnowledgeGraph, diagnosis: Diagnosis) -> LearningPlan:
        return self.planner.plan(
            kg=kg,
            sources=diagnosis.sources,
            weak_concepts=diagnosis.weak_concepts,
            mastery=diagnosis.mastery,
        )


class TutorAgent:
    def render(self, kg: KnowledgeGraph, plan: LearningPlan) -> str:
        lines: list[str] = []
        for idx, path in enumerate(plan.paths, start=1):
            names = " -> ".join(kg.concept(cid).name for cid in path)
            lines.append(f"Path {idx}: {names}")
        if plan.independent:
            names = ", ".join(kg.concept(cid).name for cid in sorted(plan.independent))
            lines.append(f"Standalone review: {names}")
        return "\n".join(lines) if lines else "No remediation path is required."


class GraphMASALPipeline:
    """Diagnose -> plan -> tutor pipeline mirroring the paper's three agents."""

    def __init__(
        self,
        kg: KnowledgeGraph,
        diagnoser: DiagnoserAgent | None = None,
        planner: PlannerAgent | None = None,
        tutor: TutorAgent | None = None,
    ) -> None:
        self.kg = kg
        self.diagnoser = diagnoser or DiagnoserAgent(kg)
        self.planner = planner or PlannerAgent()
        self.tutor = tutor or TutorAgent()

    def run(
        self,
        attempts: Iterable[Attempt],
        initial_mastery: Mapping[str, float],
        blind: bool = True,
    ) -> tuple[Diagnosis, LearningPlan, str]:
        diagnosis = self.diagnoser.diagnose(attempts, initial_mastery, blind=blind)
        plan = self.planner.plan(self.kg, diagnosis)
        feedback = self.tutor.render(self.kg, plan)
        return diagnosis, plan, feedback
