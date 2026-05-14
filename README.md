# GraphMASAL Minimal Reproduction Package

本目录是 GraphMASAL 复现任务的最小可运行交付单元，包含：

- 论文方法要点报告；
- 当前 public-physics 专家增强复现方案；
- 最小运行代码；
- 必要公开原始数据和生成后的专家增强数据；
- 最佳复现实验结果。

更详细的长报告见：

```text
docs/graphmasal_reproduction_report.md
```

## 1. 论文要点

GraphMASAL 是一个图驱动的多智能体自适应学习系统。核心结构包括：

| 模块 | 作用 |
|---|---|
| Dynamic Knowledge Graph | 以概念为节点、先修关系为边，维护学生 mastery 状态 |
| Diagnoser Agent | 根据学生作答历史诊断薄弱概念和误概念 |
| Planner Agent | 基于 MSMS 算法生成从已掌握概念到薄弱概念的学习路径 |
| Tutor Agent | 将规划路径转成可读的学习建议 |
| PathSim | 评价生成路径与 teacher/oracle 路径的结构、边、顺序和独立概念相似度 |

MSMS 的关键思想是 multi-source multi-sink planning：

- source：学生已掌握概念；
- sink：学生薄弱概念；
- candidate path：知识图上的 source-to-sink 路径；
- cost：由新颖度、概念难度和图 fanout 组成；
- selection：用 greedy set cover 选择覆盖薄弱概念的路径集合。

论文标称主要结果：

| 指标 | 论文标称 |
|---|---:|
| Diagnosis F1 | 0.74 |
| PathSim | 0.857 |
| Coverage | 0.98 |
| Total Cost | 14.2 |

论文使用的原始实验资产没有公开完整提供，包括 101 节点高中物理 KG、168 条先修边、200 道练习题、`linked_kp_ids`、`misconception_map`、teacher metadata、Doubao embedding/LLM 栈、Neo4j 和 LangGraph runtime。

## 2. 当前复现方案

由于没有找到同时满足“学生历史、题目文本/选项、误概念标签、先修 KG”的公开单体数据集，本复现采用更接近论文形态的公开物理数据组合：

| 数据 | 许可证 | 用途 |
|---|---|---|
| `mrohith29/high-school-physics` | MIT | 400 道高中物理选择题，含 subject、choices、answer、explanation |
| `desimfj/PHYSICS` | MIT | 2,000 道物理题，用作概念描述增强语料 |

在公开数据之上补齐专家结构：

| 补齐字段 | 用途 |
|---|---|
| 35 个物理概念 | 构成 KG 节点 |
| 48 条先修边 | 支持 MSMS 路径规划 |
| subject-to-concept 映射 | 将公开题目挂接到 KG |
| distractor misconception templates | 将错误选项转成误概念/薄弱概念证据 |
| simulated learner profiles | 替代公开数据缺失的真实学生历史 |
| attempts | 支持 Diagnoser 更新 mastery 和生成 teacher/blinded 对比 |

生成后的数据位于：

```text
data/expert_augmented_physics/
```

关键结果使用 120 个模拟学生 profile、5 个 eval seeds，共 600 个 profile/seed case。

## 3. 最佳复现结果

最佳 public-physics 专家增强配置：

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

结果：

| Method | PathSim | Coverage | Total Cost | Diagnosis F1 |
|---|---:|---:|---:|---:|
| GraphMASAL | 0.860 +/- 0.006 | 0.949 +/- 0.005 | 13.1 +/- 0.3 | 0.841 +/- 0.009 |
| Shortest-per-sink | 0.862 +/- 0.005 | 0.949 +/- 0.005 | 13.1 +/- 0.3 | 0.841 +/- 0.009 |
| w/o KG | 0.043 +/- 0.007 | 0.896 +/- 0.006 | 11.8 +/- 0.3 | 0.841 +/- 0.009 |

与论文标称对比：

| 指标 | 论文标称 | 当前复现 |
|---|---:|---:|
| Diagnosis F1 | 0.74 | 0.841 |
| PathSim | 0.857 | 0.860 |
| Coverage | 0.98 | 0.949 |
| Total Cost | 14.2 | 13.1 |

解释：

- PathSim 和 Diagnosis F1 数值达到或超过论文标称。
- Total Cost 接近论文。
- Coverage 低于论文。
- 该结果依赖专家补齐 source metadata 和误概念模板，因此是“公开数据 + 专家增强”的近似重构，不是严格的原表复刻。

## 4. 复现关键点

1. 数据形态比数据规模更关键。
   早期合成物理数据虽有 101 节点规模，但缺少真实题目结构和误概念证据，PathSim 难以接近论文。

2. MAP 有真实误概念标签，但不是物理领域。
   MAP 只有 15 道数学题，适合诊断侧验证，不适合复现论文的高中物理路径规划。

3. public-physics 是当前最接近的公开组合。
   高中物理选择题提供 choices 和 explanation，PHYSICS 提供同域语料，适合补齐 KG 和误概念模板。

4. source 定义显著影响 PathSim。
   使用可靠 learner/teacher graph source 后，MSMS 路径更接近 oracle。若 source 完全由文本诊断漂移得到，PathSim 明显下降。

5. metadata upper bound 与非上界结果必须区分。
   当部署系统获得与 teacher 完全相同的 metadata 时，PathSim/F1 可到 1.0；这只能说明实现正确，不能作为 blinded 复现主结果。

## 5. 目录结构

```text
graphmasal_minimal_repro/
  README.md
  requirements.txt
  graphmasal/
    knowledge_graph.py
    msms.py
    pathsim.py
    evaluation.py
    agents.py
    synthetic.py
    public_physics_dataset.py
  experiments/
    build_public_physics_dataset.py
    evaluate_public_physics_graphmasal.py
  data/
    high_school_physics_hf/
    physics_hf/
    expert_augmented_physics/
  results/
    public_physics_refine/path3_thr063_w14_blend10/
  docs/
    graphmasal_reproduction_report.md
```

## 6. 如何运行

安装依赖：

```bash
pip install -r requirements.txt
```

快速 smoke test：

```bash
python experiments/evaluate_public_physics_graphmasal.py \
  --output-dir results/smoke \
  --profiles 10 \
  --interactions-per-profile 8 \
  --max-exercises 60 \
  --eval-seeds 1 \
  --diagnosis-mode expert_assisted \
  --source-mode oracle \
  --max-weak-concepts 10 \
  --weak-threshold 0.63 \
  --expert-blend 1.0 \
  --max-path-len 3 \
  --k-per-pair 1
```

重建专家增强数据：

```bash
python experiments/build_public_physics_dataset.py \
  --output-dir data/expert_augmented_physics \
  --profiles 120 \
  --interactions-per-profile 24 \
  --max-exercises 240
```

复现最佳结果：

```bash
python experiments/evaluate_public_physics_graphmasal.py \
  --output-dir results/reproduce_best \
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

## 7. 主要限制

- 当前目录不包含原论文隐藏的 101 节点 curated physics KG。
- 当前 misconception map 是专家规则补齐，不是原论文教师标注。
- 学生历史是模拟的，不是公开真实学习日志。
- 本最小包不包含 Eedi/MAP 的全部探索脚本和 GPU 微调流程，只保留最终 public-physics 最小复现单元。
- 因此本包适合说明“方法能否在相近公开数据形态上复现到接近指标”，不适合宣称“严格复刻原论文实验表”。
