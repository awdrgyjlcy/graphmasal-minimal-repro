from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graphmasal.public_physics_dataset import build_public_physics_dataset


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build expert-augmented public high-school physics GraphMASAL data.")
    parser.add_argument("--hsp-path", type=Path, default=Path("data/high_school_physics_hf/high_school_physics.json"))
    parser.add_argument("--physics-aux-path", type=Path, default=Path("data/physics_hf/data/test.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/expert_augmented_physics"))
    parser.add_argument("--profiles", type=int, default=120)
    parser.add_argument("--interactions-per-profile", type=int, default=24)
    parser.add_argument("--max-exercises", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset, attempts_by_profile = build_public_physics_dataset(
        hsp_path=args.hsp_path,
        physics_aux_path=args.physics_aux_path,
        profiles=args.profiles,
        interactions_per_profile=args.interactions_per_profile,
        max_exercises=args.max_exercises,
        seed=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    concepts = []
    for concept_id in sorted(dataset.kg.concepts()):
        concept = dataset.kg.concept(concept_id)
        concepts.append(
            {
                "concept_id": concept_id,
                "name": concept.name,
                "difficulty": concept.difficulty,
                "description": concept.description,
            }
        )
    (args.output_dir / "concepts.json").write_text(
        json.dumps(concepts, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    with (args.output_dir / "prerequisites.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["prerequisite", "concept"])
        writer.writeheader()
        for prerequisite, concept in sorted(dataset.kg.graph.edges):
            writer.writerow({"prerequisite": prerequisite, "concept": concept})

    exercises = [
        {
            "exercise_id": exercise.exercise_id,
            "text": exercise.text,
            "linked_concepts": list(exercise.linked_concepts),
            "difficulty": exercise.difficulty,
            "misconception_map": dict(exercise.misconception_map),
        }
        for exercise in dataset.exercises
    ]
    write_jsonl(args.output_dir / "exercises.jsonl", exercises)

    profiles = [{"profile_id": profile.profile_id, "mastery": dict(profile.mastery)} for profile in dataset.profiles]
    write_jsonl(args.output_dir / "profiles.jsonl", profiles)

    attempt_rows: list[dict[str, object]] = []
    for profile, attempts in zip(dataset.profiles, attempts_by_profile):
        for step, attempt in enumerate(attempts):
            attempt_rows.append(
                {
                    "profile_id": profile.profile_id,
                    "step": step,
                    "exercise_id": attempt.exercise.exercise_id,
                    "correct": attempt.correct,
                    "linked_concepts": list(attempt.exercise.linked_concepts),
                    "visible_misconception_map": dict(attempt.exercise.misconception_map),
                }
            )
    write_jsonl(args.output_dir / "attempts.jsonl", attempt_rows)

    (args.output_dir / "subject_to_concepts.json").write_text(
        json.dumps({k: list(v) for k, v in sorted(dataset.subject_to_concepts.items())}, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "misconception_to_concepts.json").write_text(
        json.dumps({k: list(v) for k, v in sorted(dataset.misconception_to_concepts.items())}, indent=2),
        encoding="utf-8",
    )

    summary = {
        "concepts": len(dataset.kg.concepts()),
        "prerequisite_edges": dataset.kg.graph.number_of_edges(),
        "exercises": len(dataset.exercises),
        "profiles": len(dataset.profiles),
        "attempts": sum(len(attempts) for attempts in attempts_by_profile),
        "source_notes": dict(dataset.source_notes),
    }
    (args.output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    card = [
        "# Expert-Augmented Public Physics Dataset for GraphMASAL",
        "",
        "Public raw data:",
        "",
        "- `mrohith29/high-school-physics`: MIT, 400 high-school physics MCQs with subject, choices, answer, and explanation.",
        "- `desimfj/PHYSICS`: MIT, 2,000 physics problems used as auxiliary concept-description text.",
        "",
        "Expert-completed fields:",
        "",
        "- 35-node physics concept graph.",
        "- 48 prerequisite edges.",
        "- Subject-to-concept links.",
        "- Option-level misconception templates.",
        "- Simulated learner profiles and attempt histories.",
        "",
        f"Exercises: {summary['exercises']}",
        f"Profiles: {summary['profiles']}",
        f"Attempts: {summary['attempts']}",
        "",
        "This is closer to GraphMASAL's reported high-school physics setup than MAP,",
        "but still lacks the original paper's hidden 101-node curated KG and",
        "educator-authored misconception maps.",
    ]
    (args.output_dir / "DATASET_CARD.md").write_text("\n".join(card) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
