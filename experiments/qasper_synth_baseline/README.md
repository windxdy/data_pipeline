# Qasper Synth Baseline

这个目录维护一条面向 QASPER 的 paragraph-level synthetic QA pipeline。目标不是走 `deepeval` 默认的 token chunking，而是基于已经处理好的 QASPER section tree + paragraph 结构，先构造更好的 context，再交给 `DeepEval.generate_goldens_from_contexts()`。

当前主线已经支持：

- 单文档结构化 context 构造
- 弱多文档候选文档筛选
- doc-pair judge
- context judge
- strict / exploratory 双阈值的文档对保留
- 本地 SentenceTransformer embedding

## 总体流程

主 synthesis 流程：

`paragraphs -> coarse filter -> doc profiles -> pair pool -> doc-pair judge -> paragraph-level candidates -> context judge -> selector -> DeepEval`

其中：

- `DeepEval` 仍然负责 query / expected output / evolutions
- 本项目重点优化的是 `paragraphs -> high-quality contexts`

## 模块

- `context_builder.py`
  - 解析 QASPER nested docs
  - 规则粗筛 paragraph
  - 构造 `local_chain / section_bridge / semantic_bridge / cross_doc_bridge`
  - 构造 `DocProfile`
  - 支持 `global_topk / cluster_topk / seed_recall`
- `doc_pair_judge.py`
  - 对候选文档对做 LLM judge
  - 输出 `same_task_score / concept_overlap_score / method_family_overlap_score / bridgeability_score / redundancy_risk`
  - 同时输出：
    - `should_keep_strict`
    - `should_keep_exploratory`
- `context_judge.py`
  - 对 paragraph-level candidate context 做 LLM judge
- `context_selector.py`
  - 每篇文档选最终 contexts
  - 保留跨 section 硬约束
- `run_qasper_doc_pair_judge.py`
  - 只跑到 doc-pair judge
  - 用来诊断“哪些文档对值得桥接”
- `run_qasper_paragraph_synth.py`
  - 串联整条主 pipeline
  - 支持 strict / exploratory doc-pair keep mode

## 环境

建议使用仓库根目录 `.venv`：

```bash
source .venv/bin/activate
```

脚本会读取仓库根目录 `.env`，至少需要：

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `OPENAI_EVAL_MODEL`

当前验证通过的组合：

- `OPENAI_BASE_URL=https://timesniper.club`
- `OPENAI_EVAL_MODEL=claude-haiku-4-5`
- 本地 embedding：`models/BAAI_bge-small-en-v1.5`

推荐都显式指定本地 embedding：

```bash
--local-embedding-model-path models/BAAI_bge-small-en-v1.5
```

## Pair Pool Modes

doc-pair judge 之前，主流程可以用三种方式先构造候选文档池：

- `global_topk`
  - 对当前处理文档池直接做 profile embedding top-k
- `cluster_topk`
  - 先按 profile embedding 做 topic cluster，再在 cluster 内取 top-k
  - 当前多文档推荐优先用这个
- `seed_recall`
  - 以一个 seed 文档为中心，从文档池中召回 top-k 近邻
  - 适合做 anchor-centric 诊断实验

对应参数：

- `--pair-pool-mode {global_topk,cluster_topk,seed_recall}`
- `--top-k-related-docs`
- `--cluster-similarity-threshold`
- `--seed-doc-id`
- `--seed-top-k-candidates`

## Doc-Pair Judge

这层的目标不是学术上完美判断论文关系，而是回答一个工程问题：

“这两篇文档放在一起，能不能自然地产生一条需要两边信息的问题？”

judge 输出字段包括：

- `same_task_score`
- `concept_overlap_score`
- `method_family_overlap_score`
- `bridgeability_score`
- `redundancy_risk`
- `overall_score`
- `shared_concepts`
- `bridge_type`
- `reason`
- `should_keep_strict`
- `should_keep_exploratory`

阈值：

- strict：`--doc-pair-judge-threshold`，默认 `0.68`
- exploratory：`--doc-pair-exploratory-threshold`，默认 `0.40`

## 主 Synthesis 如何消费 Strict / Exploratory

主脚本现在已经支持：

```bash
--doc-pair-keep-mode strict
--doc-pair-keep-mode exploratory
```

行为：

- `strict`
  - cross-doc candidate generation 只消费 `should_keep_strict=true` 的文档对
  - 这是默认模式
- `exploratory`
  - cross-doc candidate generation 消费 `should_keep_exploratory=true` 的文档对
  - 适合探索“边缘可试”的 multi-doc pair

无论你选哪种模式，运行目录都会同时落盘：

- `filtered_related_docs.json`
  - 当前主脚本实际消费的文档对
- `filtered_related_docs_strict.json`
- `filtered_related_docs_exploratory.json`

## 推荐用法

### 1. 只跑 Doc-Pair Judge

推荐先做这个，先判断文档对值不值得桥：

```bash
source .venv/bin/activate
PYTHONPATH=experiments/deepeval_oe_test/vendor \
python experiments/qasper_synth_baseline/run_qasper_doc_pair_judge.py \
  --split dev \
  --max-docs 10 \
  --pair-pool-mode cluster_topk \
  --top-k-related-docs 5 \
  --cluster-similarity-threshold 0.42 \
  --max-kept-related-docs 2 \
  --doc-pair-judge-threshold 0.68 \
  --doc-pair-exploratory-threshold 0.40 \
  --local-embedding-model-path models/BAAI_bge-small-en-v1.5 \
  --judge-model claude-haiku-4-5 \
  --base-url https://timesniper.club \
  --api-key "$OPENAI_API_KEY" \
  --run-name dev_doc_pair_only_v3_cluster
```

输出重点看：

- `doc_profiles.jsonl`
- `judged_doc_pairs.jsonl`
- `filtered_related_docs.json`
- `filtered_related_docs_exploratory.json`
- `summary.json`

### 2. 单文档完整生成

```bash
source .venv/bin/activate
PYTHONPATH=experiments/deepeval_oe_test/vendor \
python experiments/qasper_synth_baseline/run_qasper_paragraph_synth.py \
  --split dev \
  --doc-id 1503.00841 \
  --local-embedding-model-path models/BAAI_bge-small-en-v1.5 \
  --judge-model claude-haiku-4-5 \
  --base-url https://timesniper.club \
  --api-key "$OPENAI_API_KEY" \
  --max-contexts-per-document 4 \
  --max-context-size 3 \
  --max-local-candidates 6 \
  --max-section-bridge-candidates 6 \
  --max-semantic-bridge-candidates 6 \
  --context-judge-threshold 0.65 \
  --max-goldens-per-context 1 \
  --max-concurrent 1 \
  --include-expected-output
```

### 3. 弱多文档生成，strict 模式

```bash
source .venv/bin/activate
PYTHONPATH=experiments/deepeval_oe_test/vendor \
python experiments/qasper_synth_baseline/run_qasper_paragraph_synth.py \
  --split dev \
  --max-docs 10 \
  --pair-pool-mode cluster_topk \
  --top-k-related-docs 5 \
  --cluster-similarity-threshold 0.42 \
  --doc-pair-keep-mode strict \
  --max-kept-related-docs 2 \
  --doc-pair-judge-threshold 0.68 \
  --doc-pair-exploratory-threshold 0.40 \
  --max-cross-doc-bridge-candidates 2 \
  --local-embedding-model-path models/BAAI_bge-small-en-v1.5 \
  --max-contexts-per-document 4 \
  --max-local-candidates 2 \
  --max-section-bridge-candidates 2 \
  --max-semantic-bridge-candidates 2 \
  --context-judge-threshold 0.65 \
  --max-goldens-per-context 1 \
  --max-concurrent 1 \
  --include-expected-output
```

### 4. 弱多文档生成，exploratory 模式

```bash
source .venv/bin/activate
PYTHONPATH=experiments/deepeval_oe_test/vendor \
python experiments/qasper_synth_baseline/run_qasper_paragraph_synth.py \
  --split dev \
  --max-docs 10 \
  --pair-pool-mode cluster_topk \
  --top-k-related-docs 5 \
  --cluster-similarity-threshold 0.42 \
  --doc-pair-keep-mode exploratory \
  --max-kept-related-docs 2 \
  --doc-pair-judge-threshold 0.68 \
  --doc-pair-exploratory-threshold 0.40 \
  --max-cross-doc-bridge-candidates 2 \
  --local-embedding-model-path models/BAAI_bge-small-en-v1.5 \
  --max-contexts-per-document 4 \
  --max-local-candidates 2 \
  --max-section-bridge-candidates 2 \
  --max-semantic-bridge-candidates 2 \
  --context-judge-threshold 0.65 \
  --skip-synthesis
```

## 关键输出文件

主 synthesis 运行目录下会写：

- `paragraph_chunks.jsonl`
- `filtered_paragraphs.jsonl`
- `doc_profiles.jsonl`
- `judged_doc_pairs.jsonl`
- `filtered_related_docs.json`
- `filtered_related_docs_strict.json`
- `filtered_related_docs_exploratory.json`
- `cluster_members_by_doc.json`
- `candidate_contexts.jsonl`
- `judged_contexts.jsonl`
- `selected_contexts.jsonl`
- `contexts.jsonl`
- `goldens.jsonl`
- `summary.json`

其中：

- `candidate_contexts.jsonl`
  - 包含 `local_chain / section_bridge / semantic_bridge / cross_doc_bridge`
- `selected_contexts.jsonl`
  - 包含 `source_doc_ids`
  - 包含硬特征：
    - `num_unique_sections`
    - `is_cross_section`
    - `is_same_section`
    - `num_paragraphs`
    - `max_section_distance`

## 当前真实状态

当前代码状态是：

- `run_qasper_doc_pair_judge.py`
  - 支持 `global_topk / cluster_topk / seed_recall`
  - 支持 strict / exploratory 双阈值输出
- `run_qasper_paragraph_synth.py`
  - 已经支持 `--doc-pair-keep-mode strict|exploratory`
  - 默认消费 strict pair

当前推荐的工作顺序：

1. 先跑 `run_qasper_doc_pair_judge.py`
2. 看 `judged_doc_pairs.jsonl`
3. 只有当文档对真的值得桥接时，再继续 paragraph-level cross-doc candidate 和 synthesis
