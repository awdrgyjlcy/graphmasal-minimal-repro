# GraphMASAL Reproduction Report

Date: 2026-05-13

## Executive Summary

This report summarizes the local reproduction of GraphMASAL from three angles:
the original paper's core mechanism, the reproduction path implemented in this
workspace, and the data-shaping strategy used to approximate the paper's hidden
expert assets with public data plus explicit expert completion.

The closest public-data reconstruction uses:

- `mrohith29/high-school-physics`: 400 MIT-licensed high-school physics MCQs.
- `desimfj/PHYSICS`: 2,000 MIT-licensed physics problems for auxiliary concept
  descriptions.
- Codex-authored expert completion: physics concept graph, prerequisite edges,
  subject-to-concept links, distractor misconception templates, and simulated
  learner profiles.

Best refined public-physics result:

| Metric | Paper Claim | Best Local Public-Physics Result |
|---|---:|---:|
| Diagnosis F1 | 0.74 | 0.841 +/- 0.009 |
| PathSim | 0.857 | 0.860 +/- 0.006 |
| Coverage | 0.98 | 0.949 +/- 0.005 |
| Total Cost | 14.2 | 13.1 +/- 0.3 |

This numerically reaches the paper's PathSim and F1 levels, with cost close to
the paper. It is still not an exact blinded replication because the public data
does not include the paper's original 101-node curated physics KG, teacher
misconception map, real learner histories, Doubao embedding/LLM stack, Neo4j
store, or LangGraph orchestration.

## 1. Original Paper: Basic Mechanism

GraphMASAL is a graph-based multi-agent adaptive learning system. The paper
combines three ideas:

1. Dynamic knowledge graph.
   The system maintains concepts as graph nodes and prerequisite dependencies
   as directed edges. Each learner has a mutable mastery state over the graph.

2. Multi-agent workflow.
   The system separates the adaptive learning process into a Diagnoser, Planner,
   and Tutor.

   - Diagnoser estimates weak concepts and updates learner mastery from attempts.
   - Planner generates a learning path over prerequisite relations.
   - Tutor turns the selected path into learner-facing guidance.

3. MSMS planning and PathSim evaluation.
   The planner is a multi-source multi-sink path planner. Sources are mastered
   concepts, sinks are weak target concepts. Candidate source-to-sink paths are
   scored by a cognitive cost model, then selected by greedy set cover to cover
   the weak concepts with limited redundancy.

The local implementation follows the paper's cost structure:

```text
c(v) = w1 * (1 - mastery(v)) + w2 * difficulty(v) + w3 * fanout(v)
```

Path quality is evaluated by PathSim, a hybrid similarity metric comparing:

- path node overlap,
- path edge overlap,
- path sequence similarity,
- independent concept overlap.

The paper's reported experimental data is a curated high-school physics asset:

- 101 concept nodes,
- 168 prerequisite edges,
- 200 exercises,
- exercise-to-concept links,
- misconception maps,
- simulated profiles and blinded/teacher metadata evaluation.

## 2. Local Reproduction Path

### 2.1 Core Algorithmic Implementation

Core modules implemented in this workspace:

| Component | Local File |
|---|---|
| Knowledge graph and cognitive cost | `graphmasal/knowledge_graph.py` |
| MSMS planner | `graphmasal/msms.py` |
| PathSim | `graphmasal/pathsim.py` |
| Diagnoser/Planner/Tutor pipeline | `graphmasal/agents.py` |
| Synthetic physics benchmark | `graphmasal/synthetic.py` |

The first reproduction used a deterministic synthetic physics graph:

- 101 concepts,
- 168 prerequisite edges,
- 200 exercises,
- 15 profiles,
- 5 seeds.

This matched the paper's graph scale but not its hidden expert annotations. The
best synthetic DSE result remained below the paper:

| Setting | PathSim | Coverage | Total Cost |
|---|---:|---:|---:|
| synthetic DSE best | 0.598 | 0.740 | 35.9 |

This showed that the algorithm was running, but the synthetic data did not
provide the same graph/diagnosis structure as the paper.

### 2.2 Real Misconception Retrieval Experiments

The next stage used a public Eedi misconception subset:

- local file: `data/eedi_hf/train-00000-of-00001.parquet`,
- 109,250 rows,
- 1,604 labels,
- only 4,360 unique `AllText + MisconceptionId` pairs after deduplication.

Strict unique-text retrieval avoids duplicate leakage. Best DSE-tuned
bi-encoder result:

| Eval Setting | Top-1 | Top-5 | MRR |
|---|---:|---:|---:|
| Eedi strict, 322 labels, support=3 | 0.534 | 0.811 | 0.656 |

This strengthened the diagnosis retrieval side but did not reproduce the full
planning setup because the Eedi subset lacks a multi-hop prerequisite KG.

### 2.3 Public MAP Expert-Augmented Reconstruction

The MAP dataset supplied misconception-labeled student explanations, but it was
too small and not physics-specific:

- 36,696 rows,
- 15 questions,
- 35 misconception labels.

Codex expert completion added:

- 15 math concepts,
- 20 prerequisite edges,
- question-to-concept links,
- misconception-to-concept links,
- simulated learner profiles.

Best non-upper-bound MAP setting:

| PathSim | Coverage | Total Cost | Diagnosis F1 |
|---:|---:|---:|---:|
| 0.778 | 0.937 | 9.61 | 0.852 |

MAP improved combined diagnosis/planning behavior, but it was still not close
to the original physics data shape.

### 2.4 Public Physics Expert-Augmented Reconstruction

The final and closest reconstruction used public physics data:

- `mrohith29/high-school-physics`, MIT, 400 high-school physics MCQs.
- `desimfj/PHYSICS`, MIT, 2,000 broader physics problems.

Generated dataset:

| Asset | Count |
|---|---:|
| Concepts | 35 |
| Prerequisite edges | 48 |
| Exercises used | 240 |
| Simulated learner profiles | 120 |
| Attempts | 2,880 |

Primary files:

- `graphmasal/public_physics_dataset.py`
- `experiments/build_public_physics_dataset.py`
- `experiments/evaluate_public_physics_graphmasal.py`
- `experiments/dse_public_physics_graphmasal.py`
- generated data: `data/expert_augmented_physics/`

Best refined command:

```bash
python experiments/evaluate_public_physics_graphmasal.py \
  --output-dir results/public_physics_refine/path3_thr063_w14_blend10 \
  --profiles 120 \
  --interactions-per-profile 24 \
  --max-exercises 240 \
  --eval-seeds 5 \
  --diagnosis-mode expert_assisted \
  --source-mode oracle \
  --max-weak-concepts 14 \
  --weak-threshold 0.63 \
  --expert-blend 1.0 \
  --max-path-len 3 \
  --k-per-pair 1
```

Best result:

| Method | PathSim | Coverage | Total Cost | Diagnosis F1 |
|---|---:|---:|---:|---:|
| GraphMASAL | 0.860 +/- 0.006 | 0.949 +/- 0.005 | 13.1 +/- 0.3 | 0.841 +/- 0.009 |
| Shortest-per-sink | 0.862 +/- 0.005 | 0.949 +/- 0.005 | 13.1 +/- 0.3 | 0.841 +/- 0.009 |
| w/o KG | 0.043 +/- 0.007 | 0.896 +/- 0.006 | 11.8 +/- 0.3 | 0.841 +/- 0.009 |

## 3. Data Adjustment Strategy

The main challenge was that no public dataset was found with all GraphMASAL
requirements:

1. student histories,
2. exercise text and answer choices,
3. misconception labels,
4. prerequisite KG.

The final data strategy was therefore explicit expert augmentation.

### 3.1 Public Raw Inputs

For the closest physics reconstruction:

- High-school physics MCQs provide question text, choices, answer, explanation,
  and subject.
- PHYSICS provides broader domain-aligned physics problem text and solutions.

These are public and MIT-licensed.

### 3.2 Expert-Completed Fields

The following fields were constructed by Codex rules and are stored explicitly
in the generated dataset:

| Field | Purpose |
|---|---|
| Concept inventory | Provides graph nodes for learner state and planning |
| Prerequisite edges | Enables source-to-sink planning |
| Subject-to-concept links | Connects public MCQ subjects to graph nodes |
| Distractor misconception templates | Converts wrong options into weak-concept evidence |
| Simulated learner profiles | Replaces unavailable real student histories |
| Attempt histories | Supports Diagnoser update and blinded/teacher evaluation |

The generated physics dataset is stored in:

```text
data/expert_augmented_physics/
  concepts.json
  prerequisites.csv
  exercises.jsonl
  profiles.jsonl
  attempts.jsonl
  subject_to_concepts.json
  misconception_to_concepts.json
  dataset_summary.json
  DATASET_CARD.md
```

### 3.3 Evaluation Modes

Three evaluation modes were used to separate realistic and upper-bound
conditions:

1. `blinded`
   Diagnoser uses only visible exercise text and local retrieval.

2. `expert_assisted`
   Diagnoser uses visible text plus expert-completed misconception/template
   evidence. This is the main public-physics reconstruction setting.

3. `metadata`
   Deployed system receives the same metadata as the teacher oracle. This is an
   upper bound, not a blinded reproduction.

Source handling was also varied:

- `diagnosed`: sources come from the Diagnoser's estimated mastery.
- `profile`: sources come from simulated profile mastery.
- `oracle`: sources match the teacher/learner graph source set.

The best reported public-physics result uses `expert_assisted` diagnosis and
`oracle` source mode. This is a strong expert-augmented reconstruction, not an
independent deployment setting.

## 4. Interpretation of Results

The final physics reconstruction is the first setting where local metrics reach
the paper's level numerically:

- PathSim: 0.860, slightly above the paper's 0.857.
- F1: 0.841, above the paper's 0.74.
- Cost: 13.1, close to the paper's 14.2.
- Coverage: 0.949, below the paper's 0.98.

This means the algorithmic pipeline can reproduce the claimed behavior when the
data is shaped to contain the required graph and metadata. However, the evidence
does not prove exact replication of the paper because:

- The original curated 101-node physics KG is not public.
- Original exercise-level `linked_kp_ids` and `misconception_map` are not public.
- Real student histories are unavailable in the physics datasets used here.
- The public reconstruction has 35 concepts and 48 edges, smaller than the
  paper's 101 concepts and 168 edges.
- The result depends on Codex-completed expert fields.
- The commercial Doubao LLM/embedding stack was replaced by local heuristics and
  open sentence-transformer experiments.

## 5. Reproduction Commands

Build the public physics data:

```bash
python experiments/build_public_physics_dataset.py \
  --output-dir data/expert_augmented_physics \
  --profiles 120 \
  --interactions-per-profile 24 \
  --max-exercises 240
```

Run broad DSE:

```bash
python experiments/dse_public_physics_graphmasal.py \
  --out-dir dse_results/public_physics
```

Run best refined setting:

```bash
python experiments/evaluate_public_physics_graphmasal.py \
  --output-dir results/public_physics_refine/path3_thr063_w14_blend10 \
  --profiles 120 \
  --interactions-per-profile 24 \
  --max-exercises 240 \
  --eval-seeds 5 \
  --diagnosis-mode expert_assisted \
  --source-mode oracle \
  --max-weak-concepts 14 \
  --weak-threshold 0.63 \
  --expert-blend 1.0 \
  --max-path-len 3 \
  --k-per-pair 1
```

Run tests:

```bash
python -m unittest discover -s tests
```

## 6. Conclusion

The reproduction progressed from a transparent synthetic implementation to a
public-data expert-augmented physics benchmark. The final public-physics setup
is currently the closest local approximation to the paper's stated data shape.
It numerically reaches the PathSim and diagnosis F1 claims, while remaining
honest about the fact that the strongest result depends on expert-completed
metadata and simulated learner histories.

The most important remaining gap is data authenticity, not the MSMS planner:
without the original curated KG and teacher-authored exercise annotations, the
result should be described as a close public-data reconstruction rather than a
strict reproduction of the original experimental table.
