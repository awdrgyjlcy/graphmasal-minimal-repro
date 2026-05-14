from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import random
from typing import Mapping

import networkx as nx

from .knowledge_graph import KnowledgeGraph
from .synthetic import Attempt, Exercise, StudentProfile


@dataclass(frozen=True)
class PublicPhysicsDataset:
    kg: KnowledgeGraph
    exercises: list[Exercise]
    profiles: list[StudentProfile]
    subject_to_concepts: Mapping[str, tuple[str, ...]]
    misconception_to_concepts: Mapping[str, tuple[str, ...]]
    source_notes: Mapping[str, str]


CONCEPTS: dict[str, tuple[str, float, str]] = {
    "measurement_units": ("Measurement and units", 0.16, "SI units, dimensional consistency, and unit conversion."),
    "vectors": ("Vectors", 0.22, "Vector magnitude, direction, components, and addition."),
    "kinematics_motion": ("Kinematics", 0.28, "Position, displacement, velocity, acceleration, and motion graphs."),
    "projectile_motion": ("Projectile motion", 0.40, "Two-dimensional motion under gravity with independent components."),
    "newton_laws": ("Newton's laws", 0.36, "Force, mass, acceleration, free-body diagrams, and equilibrium of forces."),
    "friction": ("Friction", 0.44, "Static and kinetic friction and normal-force dependence."),
    "circular_motion": ("Circular motion", 0.48, "Centripetal acceleration, centripetal force, and orbital motion."),
    "work_energy": ("Work and energy", 0.42, "Work, kinetic energy, potential energy, and energy conservation."),
    "power": ("Power", 0.38, "Rate of doing work and energy transfer per unit time."),
    "momentum": ("Momentum and impulse", 0.46, "Momentum conservation, impulse, collisions, and explosions."),
    "rotational_motion": ("Rotational motion", 0.55, "Torque, angular variables, moment of inertia, and rotational equilibrium."),
    "gravitation": ("Gravitation", 0.52, "Newtonian gravity, orbital speed, and gravitational field."),
    "shm": ("Simple harmonic motion", 0.56, "Oscillation period, restoring force, phase, and energy."),
    "waves": ("Waves", 0.42, "Wave speed, frequency, wavelength, superposition, and standing waves."),
    "sound": ("Sound", 0.40, "Sound waves, intensity, resonance, and Doppler effect."),
    "heat_temperature": ("Heat and temperature", 0.30, "Temperature scales, heat transfer, heat capacity, and calorimetry."),
    "thermal_expansion": ("Thermal expansion", 0.38, "Linear, area, and volume expansion with temperature."),
    "gas_laws": ("Gas laws", 0.48, "Ideal gas law, pressure, volume, temperature, and thermodynamic processes."),
    "thermodynamics_laws": ("Thermodynamics laws", 0.58, "First law, work, heat, internal energy, and heat engines."),
    "electrostatics": ("Electrostatics", 0.40, "Charge, Coulomb force, electric field, and electric potential."),
    "capacitance": ("Capacitance", 0.52, "Capacitors, stored energy, dielectric effects, and circuits with capacitors."),
    "current_resistance": ("Current and resistance", 0.38, "Current, voltage, resistance, Ohm's law, and electrical power."),
    "dc_circuits": ("DC circuits", 0.50, "Series and parallel circuits, Kirchhoff laws, and equivalent resistance."),
    "magnetism": ("Magnetism", 0.50, "Magnetic field, force on moving charge, and force on current-carrying wires."),
    "electromagnetic_induction": ("Electromagnetic induction", 0.60, "Flux, Faraday's law, Lenz's law, and induced emf."),
    "electromagnetic_waves": ("Electromagnetic waves", 0.58, "EM wave propagation, spectrum, and wave-particle context."),
    "reflection": ("Reflection", 0.30, "Reflection law, mirrors, and image formation."),
    "refraction": ("Refraction", 0.38, "Snell's law, refractive index, and total internal reflection."),
    "lenses": ("Lenses and optical instruments", 0.48, "Thin lenses, focal length, magnification, and image properties."),
    "wave_optics": ("Wave optics", 0.58, "Interference, diffraction, and polarization."),
    "atomic_structure": ("Atomic structure", 0.42, "Atomic models, energy levels, spectra, and quantization."),
    "photoelectric_effect": ("Photoelectric effect", 0.54, "Photon energy, work function, threshold frequency, and stopping potential."),
    "nuclear_physics": ("Nuclear physics", 0.56, "Radioactivity, binding energy, fission, fusion, and decay."),
    "semiconductors": ("Semiconductors and diodes", 0.50, "Band structure, p-n junctions, diodes, and transistor basics."),
    "measurement_uncertainty": ("Measurement uncertainty", 0.30, "Error, significant figures, graph slope, and experimental interpretation."),
}


PREREQUISITES: tuple[tuple[str, str], ...] = (
    ("measurement_units", "vectors"),
    ("measurement_units", "kinematics_motion"),
    ("vectors", "kinematics_motion"),
    ("kinematics_motion", "projectile_motion"),
    ("vectors", "newton_laws"),
    ("kinematics_motion", "newton_laws"),
    ("newton_laws", "friction"),
    ("newton_laws", "circular_motion"),
    ("kinematics_motion", "work_energy"),
    ("newton_laws", "work_energy"),
    ("work_energy", "power"),
    ("newton_laws", "momentum"),
    ("vectors", "momentum"),
    ("newton_laws", "rotational_motion"),
    ("work_energy", "rotational_motion"),
    ("newton_laws", "gravitation"),
    ("circular_motion", "gravitation"),
    ("newton_laws", "shm"),
    ("work_energy", "shm"),
    ("shm", "waves"),
    ("waves", "sound"),
    ("measurement_units", "heat_temperature"),
    ("heat_temperature", "thermal_expansion"),
    ("heat_temperature", "gas_laws"),
    ("gas_laws", "thermodynamics_laws"),
    ("work_energy", "thermodynamics_laws"),
    ("measurement_units", "electrostatics"),
    ("vectors", "electrostatics"),
    ("electrostatics", "capacitance"),
    ("electrostatics", "current_resistance"),
    ("current_resistance", "dc_circuits"),
    ("vectors", "magnetism"),
    ("current_resistance", "magnetism"),
    ("magnetism", "electromagnetic_induction"),
    ("electromagnetic_induction", "electromagnetic_waves"),
    ("waves", "electromagnetic_waves"),
    ("waves", "reflection"),
    ("reflection", "refraction"),
    ("refraction", "lenses"),
    ("lenses", "wave_optics"),
    ("waves", "wave_optics"),
    ("electromagnetic_waves", "photoelectric_effect"),
    ("atomic_structure", "photoelectric_effect"),
    ("atomic_structure", "nuclear_physics"),
    ("current_resistance", "semiconductors"),
    ("atomic_structure", "semiconductors"),
    ("measurement_uncertainty", "measurement_units"),
    ("measurement_uncertainty", "kinematics_motion"),
)


SUBJECT_TO_CONCEPTS: dict[str, tuple[str, ...]] = {
    "Kinematics": ("measurement_units", "vectors", "kinematics_motion"),
    "Mechanics": ("kinematics_motion", "newton_laws", "work_energy", "momentum"),
    "Electrostatics and Current Electricity": (
        "electrostatics",
        "current_resistance",
        "dc_circuits",
        "capacitance",
    ),
    "Electromagnetism": ("current_resistance", "magnetism", "electromagnetic_induction"),
    "Thermodynamics": ("heat_temperature", "gas_laws", "thermodynamics_laws"),
    "Optics": ("reflection", "refraction", "lenses", "wave_optics"),
    "Atomic and Modern Physics": ("atomic_structure", "photoelectric_effect", "nuclear_physics"),
    "Electronic Devices": ("current_resistance", "semiconductors"),
    "Periodic Motion": ("shm", "waves"),
    "Waves and Oscillations": ("shm", "waves", "sound"),
}


DOMAIN_TO_CONCEPTS: dict[str, tuple[str, ...]] = {
    "Mechanics": (
        "measurement_units",
        "vectors",
        "kinematics_motion",
        "newton_laws",
        "friction",
        "circular_motion",
        "work_energy",
        "momentum",
        "rotational_motion",
        "gravitation",
        "shm",
    ),
    "Thermodynamics": ("heat_temperature", "thermal_expansion", "gas_laws", "thermodynamics_laws"),
    "Electromagnetism": (
        "electrostatics",
        "capacitance",
        "current_resistance",
        "dc_circuits",
        "magnetism",
        "electromagnetic_induction",
        "electromagnetic_waves",
    ),
    "Optics": ("reflection", "refraction", "lenses", "wave_optics"),
    "Modern Physics": ("atomic_structure", "photoelectric_effect", "nuclear_physics", "semiconductors"),
}


MISCONCEPTION_TEMPLATES: dict[str, tuple[str, str]] = {
    "formula_recall": ("Uses the wrong formula or recalls a formula without checking conditions.", "measurement_units"),
    "unit_conversion": ("Drops units, powers of ten, or dimensional consistency.", "measurement_units"),
    "vector_scalar": ("Treats vector quantities as scalars or ignores direction/sign.", "vectors"),
    "proportionality": ("Assumes a linear proportionality where the relationship is inverse, squared, or conditional.", "measurement_units"),
    "sign_direction": ("Uses the wrong sign or direction convention.", "vectors"),
    "force_motion": ("Believes force is required to maintain motion rather than change motion.", "newton_laws"),
    "energy_conservation": ("Applies energy conservation without accounting for work, heat, or losses.", "work_energy"),
    "circuit_series_parallel": ("Confuses series and parallel circuit relationships.", "dc_circuits"),
    "field_potential": ("Confuses field, force, potential, and potential energy.", "electrostatics"),
    "image_lens": ("Confuses real/virtual image properties or lens/mirror sign conventions.", "lenses"),
    "thermal_process": ("Confuses heat, temperature, work, and internal energy.", "thermodynamics_laws"),
    "wave_relation": ("Misuses wave speed, frequency, wavelength, or phase relations.", "waves"),
    "quantum_threshold": ("Confuses photon energy, threshold frequency, and intensity.", "photoelectric_effect"),
}


SUBJECT_MISCONCEPTIONS: dict[str, tuple[str, ...]] = {
    "Kinematics": ("formula_recall", "unit_conversion", "sign_direction", "vector_scalar"),
    "Mechanics": ("force_motion", "energy_conservation", "vector_scalar", "proportionality"),
    "Electrostatics and Current Electricity": ("circuit_series_parallel", "field_potential", "unit_conversion", "proportionality"),
    "Electromagnetism": ("vector_scalar", "sign_direction", "field_potential", "formula_recall"),
    "Thermodynamics": ("thermal_process", "energy_conservation", "unit_conversion", "proportionality"),
    "Optics": ("image_lens", "sign_direction", "formula_recall", "proportionality"),
    "Atomic and Modern Physics": ("quantum_threshold", "formula_recall", "unit_conversion", "proportionality"),
    "Electronic Devices": ("circuit_series_parallel", "formula_recall", "proportionality", "unit_conversion"),
    "Periodic Motion": ("wave_relation", "formula_recall", "sign_direction", "proportionality"),
    "Waves and Oscillations": ("wave_relation", "sign_direction", "formula_recall", "unit_conversion"),
}


def build_public_physics_graph() -> KnowledgeGraph:
    kg = KnowledgeGraph()
    for concept_id, (name, difficulty, description) in CONCEPTS.items():
        kg.add_concept(concept_id, name=name, difficulty=difficulty, description=description)
    for prerequisite, concept in PREREQUISITES:
        kg.add_prerequisite(prerequisite, concept)
    return kg


def load_high_school_physics(path: Path) -> list[dict[str, object]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Expected high-school physics JSON to contain a list.")
    rows: list[dict[str, object]] = []
    for row in data:
        if not isinstance(row, dict):
            continue
        if row.get("subject") not in SUBJECT_TO_CONCEPTS:
            continue
        choices = row.get("choices")
        if not isinstance(choices, list) or len(choices) < 2:
            continue
        rows.append(row)
    return rows


def load_physics_auxiliary(path: Path, limit_per_domain: int = 80) -> list[dict[str, object]]:
    if not path.exists():
        return []
    rows: list[dict[str, object]] = []
    per_domain: dict[str, int] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            domain = str(row.get("domain", ""))
            if domain not in DOMAIN_TO_CONCEPTS:
                continue
            if per_domain.get(domain, 0) >= limit_per_domain:
                continue
            rows.append(row)
            per_domain[domain] = per_domain.get(domain, 0) + 1
    return rows


def _difficulty_from_subject(subject: str) -> float:
    concepts = SUBJECT_TO_CONCEPTS[subject]
    return sum(CONCEPTS[cid][1] for cid in concepts) / len(concepts)


def _choice_misconception(subject: str, choice_index: int) -> str:
    templates = SUBJECT_MISCONCEPTIONS.get(subject, ("formula_recall", "unit_conversion", "proportionality"))
    return templates[choice_index % len(templates)]


def _misconception_concepts(subject: str, misconception: str) -> tuple[str, ...]:
    concept_id = MISCONCEPTION_TEMPLATES.get(misconception, MISCONCEPTION_TEMPLATES["formula_recall"])[1]
    linked = SUBJECT_TO_CONCEPTS.get(subject, ())
    if concept_id in linked:
        return (concept_id,)
    return tuple(dict.fromkeys((concept_id,) + linked[:1]))


def build_public_physics_exercises(rows: list[dict[str, object]], max_exercises: int = 240) -> list[Exercise]:
    exercises: list[Exercise] = []
    answer_to_idx = {"A": 0, "B": 1, "C": 2, "D": 3}
    for row in rows[:max_exercises]:
        subject = str(row["subject"])
        choices = [str(choice) for choice in row["choices"]]
        answer = str(row.get("answer", "")).strip().upper()
        correct_idx = answer_to_idx.get(answer, -1)
        linked = SUBJECT_TO_CONCEPTS[subject]
        choice_text = "; ".join(f"{chr(65 + idx)}. {choice}" for idx, choice in enumerate(choices))
        text = (
            f"Subject: {subject}. Question: {row.get('question', '')} "
            f"Choices: {choice_text}. Explanation: {row.get('explanation', '')}"
        )
        misconception_map: dict[str, str] = {}
        for idx, _choice in enumerate(choices):
            if idx == correct_idx:
                continue
            misconception = _choice_misconception(subject, idx)
            misconception_map[chr(65 + idx)] = "|".join(_misconception_concepts(subject, misconception))
        exercises.append(
            Exercise(
                exercise_id=f"hsp_{row.get('id', len(exercises))}",
                text=text,
                linked_concepts=linked,
                difficulty=_difficulty_from_subject(subject),
                misconception_map=misconception_map,
            )
        )
    return exercises


def augment_graph_with_physics_auxiliary(kg: KnowledgeGraph, rows: list[dict[str, object]]) -> None:
    """Use PHYSICS domain coverage to enrich concept descriptions in place."""

    snippets: dict[str, list[str]] = {cid: [] for cid in kg.concepts()}
    for row in rows:
        domain = str(row.get("domain", ""))
        concepts = DOMAIN_TO_CONCEPTS.get(domain, ())
        text = str(row.get("question", ""))[:240]
        for concept_id in concepts[:4]:
            if len(snippets[concept_id]) < 3:
                snippets[concept_id].append(text)
    for concept_id, values in snippets.items():
        if not values:
            continue
        data = kg.graph.nodes[concept_id]
        data["description"] = str(data.get("description", "")) + " Example problems: " + " ".join(values)


def _row_attempt_exercise(base: Exercise, selected: str) -> Exercise:
    misconception_map = {}
    if selected in base.misconception_map:
        misconception_map = {selected: base.misconception_map[selected]}
    return replace(
        base,
        text=f"{base.text} Student selected option {selected}.",
        misconception_map=misconception_map,
    )


def build_simulated_profiles(
    kg: KnowledgeGraph,
    exercises: list[Exercise],
    profiles: int = 120,
    interactions_per_profile: int = 24,
    seed: int = 42,
) -> tuple[list[StudentProfile], list[list[Attempt]]]:
    rng = random.Random(seed)
    depths = kg.depths()
    max_depth = max(depths.values(), default=1)
    topological = list(nx.topological_sort(kg.graph)) if nx.is_directed_acyclic_graph(kg.graph) else kg.concepts()

    profile_objs: list[StudentProfile] = []
    attempts_by_profile: list[list[Attempt]] = []
    for profile_idx in range(profiles):
        ability = 0.26 + 0.58 * (profile_idx / max(1, profiles - 1)) + rng.uniform(-0.08, 0.08)
        mastery: dict[str, float] = {}
        for concept_id in kg.concepts():
            difficulty = kg.concept(concept_id).difficulty
            depth_term = 0.18 * depths.get(concept_id, 0) / max(1, max_depth)
            logit = 5.2 * (ability - difficulty - depth_term) + rng.gauss(0.0, 0.38)
            mastery[concept_id] = min(0.98, max(0.02, 1.0 / (1.0 + math.exp(-logit))))
        for node in reversed(topological):
            for prereq in kg.predecessors(node):
                mastery[prereq] = max(mastery[prereq], min(0.98, mastery[node] + 0.08))

        weak = {cid for cid, value in mastery.items() if value <= 0.58}
        if len(weak) < 8:
            weak = set(sorted(mastery, key=lambda cid: mastery[cid])[:8])
        pool = [exercise for exercise in exercises if set(exercise.linked_concepts) & weak]
        if len(pool) < interactions_per_profile:
            pool = exercises

        attempts: list[Attempt] = []
        for base in rng.sample(pool, k=min(interactions_per_profile, len(pool))):
            mean_mastery = sum(mastery[cid] for cid in base.linked_concepts) / len(base.linked_concepts)
            probability_correct = min(0.95, max(0.04, 0.10 + 0.84 * mean_mastery - 0.14 * base.difficulty))
            correct = rng.random() < probability_correct
            if correct:
                selected = "correct"
            else:
                selected = rng.choice(sorted(base.misconception_map.keys()) or ["incorrect"])
            attempts.append(Attempt(exercise=_row_attempt_exercise(base, selected), correct=correct))
        profile_objs.append(StudentProfile(profile_id=f"phys_s{profile_idx:03d}", mastery=mastery))
        attempts_by_profile.append(attempts)
    return profile_objs, attempts_by_profile


def build_public_physics_dataset(
    hsp_path: Path = Path("data/high_school_physics_hf/high_school_physics.json"),
    physics_aux_path: Path = Path("data/physics_hf/data/test.jsonl"),
    profiles: int = 120,
    interactions_per_profile: int = 24,
    max_exercises: int = 240,
    seed: int = 42,
) -> tuple[PublicPhysicsDataset, list[list[Attempt]]]:
    hsp_rows = load_high_school_physics(hsp_path)
    aux_rows = load_physics_auxiliary(physics_aux_path)
    kg = build_public_physics_graph()
    augment_graph_with_physics_auxiliary(kg, aux_rows)
    exercises = build_public_physics_exercises(hsp_rows, max_exercises=max_exercises)
    profile_objs, attempts = build_simulated_profiles(
        kg,
        exercises,
        profiles=profiles,
        interactions_per_profile=interactions_per_profile,
        seed=seed,
    )
    misconception_to_concepts = {
        key: _misconception_concepts(subject, key)
        for subject, keys in SUBJECT_MISCONCEPTIONS.items()
        for key in keys
    }
    dataset = PublicPhysicsDataset(
        kg=kg,
        exercises=exercises,
        profiles=profile_objs,
        subject_to_concepts=SUBJECT_TO_CONCEPTS,
        misconception_to_concepts=misconception_to_concepts,
        source_notes={
            "public_raw": "mrohith29/high-school-physics MCQ data plus desimfj/PHYSICS auxiliary domain text.",
            "expert_completion": "Concept inventory, prerequisite edges, subject-to-concept links, and distractor misconception templates are Codex-authored expert rules.",
            "limits": "No native student IDs or teacher misconception map; learner profiles and option-level misconception labels are simulated/expert-completed.",
        },
    )
    return dataset, attempts
