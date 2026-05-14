from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Mapping

from .knowledge_graph import KnowledgeGraph


PHYSICS_TOPICS = [
    "measurement",
    "units",
    "vectors",
    "motion",
    "velocity",
    "acceleration",
    "free fall",
    "force",
    "Newton laws",
    "friction",
    "circular motion",
    "work",
    "energy",
    "power",
    "momentum",
    "impulse",
    "collisions",
    "torque",
    "equilibrium",
    "gravitation",
    "simple harmonic motion",
    "waves",
    "sound",
    "temperature",
    "heat",
    "thermal expansion",
    "gas laws",
    "electrostatics",
    "electric field",
    "potential",
    "capacitance",
    "current",
    "resistance",
    "circuits",
    "magnetism",
    "induction",
    "optics",
    "reflection",
    "refraction",
    "lenses",
    "interference",
    "diffraction",
    "atomic model",
    "photoelectric effect",
    "nuclear physics",
]


@dataclass(frozen=True)
class Exercise:
    exercise_id: str
    text: str
    linked_concepts: tuple[str, ...]
    difficulty: float
    misconception_map: Mapping[str, str]


@dataclass(frozen=True)
class Attempt:
    exercise: Exercise
    correct: bool


@dataclass(frozen=True)
class StudentProfile:
    profile_id: str
    mastery: Mapping[str, float]

    def sources(self, threshold: float = 0.72, minimum: int = 5) -> set[str]:
        selected = {node for node, value in self.mastery.items() if value >= threshold}
        if len(selected) >= minimum:
            return selected
        ranked = sorted(self.mastery, key=lambda node: self.mastery[node], reverse=True)
        return set(ranked[:minimum])

    def weak(self, threshold: float = 0.45, minimum: int = 5) -> set[str]:
        selected = {node for node, value in self.mastery.items() if value <= threshold}
        if len(selected) >= minimum:
            return selected
        ranked = sorted(self.mastery, key=lambda node: self.mastery[node])
        return set(ranked[:minimum])


def build_synthetic_physics_graph(
    num_concepts: int = 101,
    num_edges: int = 168,
    seed: int = 0,
) -> KnowledgeGraph:
    """Create a deterministic high-school-physics-like prerequisite DAG."""

    rng = random.Random(seed)
    kg = KnowledgeGraph()
    for idx in range(num_concepts):
        topic = PHYSICS_TOPICS[idx % len(PHYSICS_TOPICS)]
        cycle = idx // len(PHYSICS_TOPICS)
        name = topic if cycle == 0 else f"{topic} {cycle + 1}"
        level = idx / max(1, num_concepts - 1)
        difficulty = min(1.0, max(0.0, 0.12 + 0.78 * level + rng.uniform(-0.04, 0.04)))
        description = (
            f"{name} in high school physics; prerequisites, formulas, "
            f"problem solving, conceptual reasoning, and common misconceptions."
        )
        kg.add_concept(f"c{idx:03d}", name=name, difficulty=difficulty, description=description)

    for idx in range(1, num_concepts):
        lower = max(0, idx - 18)
        prereq = rng.randrange(lower, idx)
        kg.add_prerequisite(f"c{prereq:03d}", f"c{idx:03d}")

    while kg.graph.number_of_edges() < num_edges:
        target = rng.randrange(1, num_concepts)
        source = rng.randrange(max(0, target - 35), target)
        if source != target:
            kg.add_prerequisite(f"c{source:03d}", f"c{target:03d}")

    return kg


def generate_exercises(
    kg: KnowledgeGraph,
    num_exercises: int = 200,
    seed: int = 1,
) -> list[Exercise]:
    rng = random.Random(seed)
    concepts = kg.concepts()
    exercises: list[Exercise] = []
    for idx in range(num_exercises):
        target = rng.choice(concepts)
        linked = {target}
        prereqs = list(kg.predecessors(target))
        rng.shuffle(prereqs)
        for prereq in prereqs[: rng.randint(0, 2)]:
            linked.add(prereq)
        linked_tuple = tuple(sorted(linked))

        names = [kg.concept(cid).name for cid in linked_tuple]
        distractor = kg.concept(rng.choice(concepts)).name
        text = (
            f"Exercise {idx}: solve a physics scenario involving {', '.join(names)}. "
            f"The statement includes measurements, formulas, diagrams, and a distractor about {distractor}."
        )
        difficulty = sum(kg.concept(cid).difficulty for cid in linked_tuple) / len(linked_tuple)
        misconception_map = {
            "A": linked_tuple[0],
            "B": linked_tuple[-1],
            "C": rng.choice(concepts),
        }
        exercises.append(
            Exercise(
                exercise_id=f"e{idx:03d}",
                text=text,
                linked_concepts=linked_tuple,
                difficulty=difficulty,
                misconception_map=misconception_map,
            )
        )
    return exercises


def generate_student_profiles(
    kg: KnowledgeGraph,
    num_profiles: int = 15,
    seed: int = 2,
) -> list[StudentProfile]:
    rng = random.Random(seed)
    profiles: list[StudentProfile] = []
    for profile_idx in range(num_profiles):
        ability = 0.28 + 0.48 * (profile_idx / max(1, num_profiles - 1)) + rng.uniform(-0.08, 0.08)
        mastery: dict[str, float] = {}
        for concept_id in kg.concepts():
            difficulty = kg.concept(concept_id).difficulty
            logit = 5.0 * (ability - difficulty) + rng.gauss(0.0, 0.55)
            value = 1.0 / (1.0 + math.exp(-logit))
            mastery[concept_id] = min(0.98, max(0.02, value))
        profiles.append(StudentProfile(profile_id=f"s{profile_idx:02d}", mastery=mastery))
    return profiles


def simulate_attempts(
    profile: StudentProfile,
    exercises: list[Exercise],
    steps: int = 15,
    seed: int = 3,
) -> list[Attempt]:
    rng = random.Random(seed)
    weak = profile.weak(threshold=0.55, minimum=12)
    weak_exercises = [
        exercise
        for exercise in exercises
        if set(exercise.linked_concepts) & weak
    ]
    pool = weak_exercises if len(weak_exercises) >= steps else exercises

    attempts: list[Attempt] = []
    for exercise in rng.sample(pool, k=min(steps, len(pool))):
        mean_mastery = sum(profile.mastery[cid] for cid in exercise.linked_concepts) / len(exercise.linked_concepts)
        probability_correct = min(0.95, max(0.05, 0.08 + 0.84 * mean_mastery - 0.12 * exercise.difficulty))
        attempts.append(Attempt(exercise=exercise, correct=rng.random() < probability_correct))
    return attempts
