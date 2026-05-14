from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Mapping

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graphmasal.agents import Diagnosis, DiagnoserAgent
from graphmasal.evaluation import coverage, mean_ci95, precision_recall_f1, unique_learning_concepts
from graphmasal.knowledge_graph import KnowledgeGraph
from graphmasal.msms import LearningPlan, MSMSPlanner
from graphmasal.pathsim import pathsim
from graphmasal.public_physics_dataset import build_public_physics_dataset


METHODS = ["GraphMASAL", "w/o KG", "Shortest-per-sink", "No-fanout penalty", "Random Path"]


def concepts_from_misconception_map(misconception_map: Mapping[str, str]) -> set[str]:
    concepts: set[str] = set()
    for value in misconception_map.values():
        for concept_id in str(value).split("|"):
            if concept_id:
                concepts.add(concept_id)
    return concepts


def shortest_per_sink_plan(
    kg: KnowledgeGraph,
    sources: set[str],
    weak: set[str],
    mastery: Mapping[str, float],
    max_path_len: int,
    fanout_weight: float = 0.2,
) -> LearningPlan:
    weight = kg.edge_weight_function(mastery=mastery, fanout_weight=fanout_weight)
    paths: list[tuple[str, ...]] = []
    independent: set[str] = set()
    for sink in sorted(weak):
        best_path: tuple[str, ...] | None = None
        best_cost = float("inf")
        for source in sorted(sources):
            try:
                path = tuple(nx.dijkstra_path(kg.graph, source, sink, weight=weight))
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
            if len(path) - 1 > max_path_len:
                continue
            cost = sum(weight(path[i], path[i + 1], {}) for i in range(len(path) - 1))
            if cost < best_cost:
                best_path = path
                best_cost = cost
        if best_path is None:
            independent.add(sink)
        else:
            paths.append(best_path)
    return LearningPlan(paths=tuple(paths), independent=frozenset(independent))


def random_path_plan(
    kg: KnowledgeGraph,
    sources: set[str],
    weak: set[str],
    max_path_len: int,
    rng: random.Random,
) -> LearningPlan:
    paths: list[tuple[str, ...]] = []
    independent: set[str] = set()
    for sink in sorted(weak):
        source_order = list(sources)
        rng.shuffle(source_order)
        chosen: tuple[str, ...] | None = None
        for source in source_order[: min(8, len(source_order))]:
            try:
                candidates = list(nx.all_simple_paths(kg.graph, source, sink, cutoff=max_path_len))
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                candidates = []
            if candidates:
                chosen = tuple(rng.choice(candidates))
                break
        if chosen is None:
            independent.add(sink)
        else:
            paths.append(chosen)
    return LearningPlan(paths=tuple(paths), independent=frozenset(independent))


def teacher_metadata_diagnosis(
    kg: KnowledgeGraph,
    attempts,
    initial_mastery: Mapping[str, float],
    max_weak_concepts: int,
    source_threshold: float,
    weak_threshold: float,
    correct_gain: float = 0.10,
    incorrect_penalty: float = 0.22,
) -> Diagnosis:
    mastery = {cid: float(initial_mastery.get(cid, 0.0)) for cid in kg.concepts()}
    weak_votes: dict[str, float] = {}
    for attempt in attempts:
        linked = [cid for cid in attempt.exercise.linked_concepts if cid in mastery]
        misconception_concepts = concepts_from_misconception_map(attempt.exercise.misconception_map)
        misconception_concepts = {cid for cid in misconception_concepts if cid in mastery}
        if attempt.correct:
            for cid in linked:
                mastery[cid] = min(1.0, mastery[cid] + correct_gain * (1.0 - mastery[cid]))
            continue
        weak = set(linked) | misconception_concepts
        for cid in weak:
            mastery[cid] = max(0.0, mastery[cid] * (1.0 - incorrect_penalty))
            weak_votes[cid] = weak_votes.get(cid, 0.0) + (1.0 if cid in linked else 0.75)
            for prereq in kg.predecessors(cid):
                mastery[prereq] = max(0.0, mastery[prereq] * (1.0 - incorrect_penalty * 0.25))
                weak_votes[prereq] = weak_votes.get(prereq, 0.0) + 0.25

    sources = {cid for cid, value in mastery.items() if value >= source_threshold}
    if len(sources) < 5:
        sources = set(sorted(mastery, key=lambda cid: mastery[cid], reverse=True)[:5])
    weak = {cid for cid, value in mastery.items() if value <= weak_threshold and weak_votes.get(cid, 0.0) > 0}
    if len(weak) < 5:
        ranked = sorted(weak_votes, key=lambda cid: (weak_votes[cid], -mastery[cid]), reverse=True)
        weak.update(ranked[: 5 - len(weak)])
    if max_weak_concepts > 0 and len(weak) > max_weak_concepts:
        weak = set(
            sorted(
                weak,
                key=lambda cid: (weak_votes.get(cid, 0.0), 1.0 - mastery[cid], len(kg.predecessors(cid))),
                reverse=True,
            )[:max_weak_concepts]
        )
    return Diagnosis(sources=frozenset(sources), weak_concepts=frozenset(weak), mastery=mastery)


def expert_augmented_diagnosis(
    base: Diagnosis,
    attempts,
    mastery: Mapping[str, float],
    max_weak_concepts: int,
    blend: float,
) -> Diagnosis:
    votes = {cid: max(0.0, 1.0 - float(mastery.get(cid, 0.5))) for cid in base.weak_concepts}
    for attempt in attempts:
        if attempt.correct:
            continue
        for cid in attempt.exercise.linked_concepts:
            votes[cid] = votes.get(cid, 0.0) + blend
        for cid in concepts_from_misconception_map(attempt.exercise.misconception_map):
            votes[cid] = votes.get(cid, 0.0) + 0.8 * blend
    ranked = sorted(votes, key=lambda cid: (votes[cid], 1.0 - float(mastery.get(cid, 0.5)), cid), reverse=True)
    weak = set(base.weak_concepts) | set(ranked[:max_weak_concepts])
    if max_weak_concepts > 0 and len(weak) > max_weak_concepts:
        weak = set(ranked[:max_weak_concepts])
    return Diagnosis(sources=base.sources, weak_concepts=frozenset(weak), mastery=base.mastery)


def sources_from_mastery(mastery: Mapping[str, float], threshold: float, minimum: int = 5) -> frozenset[str]:
    sources = {cid for cid, value in mastery.items() if float(value) >= threshold}
    if len(sources) >= minimum:
        return frozenset(sources)
    ranked = sorted(mastery, key=lambda cid: float(mastery[cid]), reverse=True)
    return frozenset(ranked[:minimum])


def evaluate(args: argparse.Namespace) -> tuple[list[dict[str, object]], dict[str, dict[str, float]]]:
    dataset, attempts_by_profile = build_public_physics_dataset(
        hsp_path=args.hsp_path,
        physics_aux_path=args.physics_aux_path,
        profiles=args.profiles,
        interactions_per_profile=args.interactions_per_profile,
        max_exercises=args.max_exercises,
        seed=args.seed,
    )
    kg = dataset.kg
    diagnoser = DiagnoserAgent(
        kg,
        retrieval_top_k=args.top_k,
        max_weak_concepts=args.max_weak_concepts,
        source_threshold=args.source_threshold,
        weak_threshold=args.weak_threshold,
    )
    msms = MSMSPlanner(
        max_path_len=args.max_path_len,
        k_per_pair=args.k_per_pair,
        novelty_weight=args.novelty_weight,
        difficulty_weight=args.difficulty_weight,
        fanout_weight=args.fanout_weight,
    )
    no_fanout = MSMSPlanner(
        max_path_len=args.max_path_len,
        k_per_pair=args.k_per_pair,
        novelty_weight=args.novelty_weight,
        difficulty_weight=args.difficulty_weight,
        fanout_weight=0.0,
    )

    rows: list[dict[str, object]] = []
    for seed_offset in range(args.eval_seeds):
        for profile, attempts in zip(dataset.profiles, attempts_by_profile):
            rng = random.Random(args.seed * 10000 + seed_offset * 1000 + int(profile.profile_id[-3:]))
            shuffled_attempts = list(attempts)
            rng.shuffle(shuffled_attempts)
            oracle_diag = teacher_metadata_diagnosis(
                kg,
                shuffled_attempts,
                profile.mastery,
                max_weak_concepts=args.max_weak_concepts,
                source_threshold=args.source_threshold,
                weak_threshold=args.weak_threshold,
            )
            blind_diag = diagnoser.diagnose(shuffled_attempts, profile.mastery, blind=True)
            if args.diagnosis_mode == "metadata":
                graphmasal_diag = teacher_metadata_diagnosis(
                    kg,
                    shuffled_attempts,
                    profile.mastery,
                    max_weak_concepts=args.max_weak_concepts,
                    source_threshold=args.source_threshold,
                    weak_threshold=args.weak_threshold,
                )
            elif args.diagnosis_mode == "expert_assisted":
                graphmasal_diag = expert_augmented_diagnosis(
                    blind_diag,
                    shuffled_attempts,
                    profile.mastery,
                    max_weak_concepts=args.max_weak_concepts,
                    blend=args.expert_blend,
                )
            else:
                graphmasal_diag = blind_diag

            if args.source_mode == "profile":
                graphmasal_diag = Diagnosis(
                    sources=sources_from_mastery(profile.mastery, args.source_threshold),
                    weak_concepts=graphmasal_diag.weak_concepts,
                    mastery=graphmasal_diag.mastery,
                )
            elif args.source_mode == "oracle":
                graphmasal_diag = Diagnosis(
                    sources=oracle_diag.sources,
                    weak_concepts=graphmasal_diag.weak_concepts,
                    mastery=graphmasal_diag.mastery,
                )

            oracle_plan = msms.plan(kg, oracle_diag.sources, oracle_diag.weak_concepts, oracle_diag.mastery)
            method_plans: dict[str, tuple[Diagnosis, LearningPlan]] = {
                "GraphMASAL": (
                    graphmasal_diag,
                    msms.plan(kg, graphmasal_diag.sources, graphmasal_diag.weak_concepts, graphmasal_diag.mastery),
                ),
                "w/o KG": (graphmasal_diag, LearningPlan(paths=(), independent=frozenset(graphmasal_diag.weak_concepts))),
                "Shortest-per-sink": (
                    graphmasal_diag,
                    shortest_per_sink_plan(
                        kg,
                        set(graphmasal_diag.sources),
                        set(graphmasal_diag.weak_concepts),
                        graphmasal_diag.mastery,
                        args.max_path_len,
                    ),
                ),
                "No-fanout penalty": (
                    graphmasal_diag,
                    no_fanout.plan(kg, graphmasal_diag.sources, graphmasal_diag.weak_concepts, graphmasal_diag.mastery),
                ),
                "Random Path": (
                    graphmasal_diag,
                    random_path_plan(
                        kg,
                        set(graphmasal_diag.sources),
                        set(graphmasal_diag.weak_concepts),
                        args.max_path_len,
                        rng,
                    ),
                ),
            }

            for method in METHODS:
                diag, plan = method_plans[method]
                p, r, f1 = precision_recall_f1(diag.weak_concepts, oracle_diag.weak_concepts)
                rows.append(
                    {
                        "seed": seed_offset,
                        "profile": profile.profile_id,
                        "method": method,
                        "pathsim": pathsim(plan, oracle_plan),
                        "coverage": coverage(plan, oracle_diag.weak_concepts),
                        "total_cost": len(unique_learning_concepts(plan, sources=oracle_diag.sources)),
                        "diagnosis_precision": p,
                        "diagnosis_recall": r,
                        "diagnosis_f1": f1,
                        "oracle_weak_count": len(oracle_diag.weak_concepts),
                        "pred_weak_count": len(diag.weak_concepts),
                        "path_count": len(plan.paths),
                        "independent_count": len(plan.independent),
                    }
                )

    summary: dict[str, dict[str, float]] = {}
    for method in METHODS:
        method_rows = [row for row in rows if row["method"] == method]
        summary[method] = {}
        for metric in ["pathsim", "coverage", "total_cost", "diagnosis_precision", "diagnosis_recall", "diagnosis_f1"]:
            values = [float(row[metric]) for row in method_rows]
            metric_mean, metric_ci = mean_ci95(values)
            summary[method][metric] = metric_mean
            summary[method][f"{metric}_ci95"] = metric_ci
        summary[method]["n"] = float(len(method_rows))
    return rows, summary


def write_outputs(rows: list[dict[str, object]], summary: dict[str, dict[str, float]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "public_physics_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "public_physics_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def print_summary(summary: dict[str, dict[str, float]]) -> None:
    print("Method, PathSim, Coverage, Total Cost, Diagnosis F1")
    for method in METHODS:
        metrics = summary[method]
        print(
            f"{method}, "
            f"{metrics['pathsim']:.3f}+/-{metrics['pathsim_ci95']:.3f}, "
            f"{metrics['coverage']:.3f}+/-{metrics['coverage_ci95']:.3f}, "
            f"{metrics['total_cost']:.1f}+/-{metrics['total_cost_ci95']:.1f}, "
            f"{metrics['diagnosis_f1']:.3f}+/-{metrics['diagnosis_f1_ci95']:.3f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate GraphMASAL on expert-augmented public physics data.")
    parser.add_argument("--hsp-path", type=Path, default=Path("data/high_school_physics_hf/high_school_physics.json"))
    parser.add_argument("--physics-aux-path", type=Path, default=Path("data/physics_hf/data/test.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/public_physics_graphmasal"))
    parser.add_argument("--profiles", type=int, default=120)
    parser.add_argument("--interactions-per-profile", type=int, default=24)
    parser.add_argument("--max-exercises", type=int, default=240)
    parser.add_argument("--eval-seeds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-weak-concepts", type=int, default=14)
    parser.add_argument("--source-threshold", type=float, default=0.62)
    parser.add_argument("--weak-threshold", type=float, default=0.52)
    parser.add_argument("--expert-blend", type=float, default=0.65)
    parser.add_argument("--diagnosis-mode", choices=["expert_assisted", "blinded", "metadata"], default="expert_assisted")
    parser.add_argument("--source-mode", choices=["diagnosed", "profile", "oracle"], default="diagnosed")
    parser.add_argument("--max-path-len", type=int, default=10)
    parser.add_argument("--k-per-pair", type=int, default=3)
    parser.add_argument("--novelty-weight", type=float, default=0.5)
    parser.add_argument("--difficulty-weight", type=float, default=0.3)
    parser.add_argument("--fanout-weight", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows, summary = evaluate(args)
    write_outputs(rows, summary, args.output_dir)
    print_summary(summary)
    print(f"Wrote summary to {args.output_dir / 'public_physics_summary.json'}")


if __name__ == "__main__":
    main()
