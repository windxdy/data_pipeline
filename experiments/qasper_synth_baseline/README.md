# Qasper Paragraph Synth Baseline

这个目录提供一版面向 Qasper 的基础 pipeline：

- 不改 `deepeval` 源码
- 不使用 `generate_goldens_from_docs()` 的默认 token chunking
- 直接把 Qasper `nested.jsonl` 里的 paragraph 当成 chunk 单元
- 当前主流程已经切到结构化 context pipeline：
  - paragraph 解析
  - 规则粗筛
  - candidate context 提名
  - LLM context judge
  - context selector
  - 最后调用 `generate_goldens_from_contexts()`

## 模块

- `context_builder.py`
  - 负责 paragraph 解析、规则粗筛、single-doc / weak multi-doc candidate context 生成
- `context_judge.py`
  - 负责对 candidate contexts 做 LLM 打分
- `context_selector.py`
  - 负责每篇文档的最终 context 选择与去重
- `run_qasper_paragraph_synth.py`
  - 负责串联整条 pipeline，并把 selected contexts 交给 DeepEval
  - 支持 `top-k` 相似论文分组和 `cross_doc_bridge`

## 运行方式

建议优先复用仓库根目录的 `.venv`，并把 `deepeval` vendor 目录挂到 `PYTHONPATH`：

```bash
source .venv/bin/activate
PYTHONPATH=experiments/deepeval_oe_test/vendor \
python experiments/qasper_synth_baseline/run_qasper_paragraph_synth.py \
  --split dev \
  --max-docs 5 \
  --local-embedding-model-path models/BAAI_bge-small-en-v1.5 \
  --max-contexts-per-document 2 \
  --max-local-candidates 6 \
  --max-section-bridge-candidates 6 \
  --max-semantic-bridge-candidates 6 \
  --context-judge-threshold 0.65 \
  --max-context-size 3 \
  --max-goldens-per-context 1 \
  --max-concurrent 1 \
  --include-expected-output
```

如果你想先只看 paragraph 和 context 构造，不调用 synthesizer：

```bash
source .venv/bin/activate
PYTHONPATH=experiments/deepeval_oe_test/vendor \
python experiments/qasper_synth_baseline/run_qasper_paragraph_synth.py \
  --split dev \
  --max-docs 5 \
  --local-embedding-model-path models/BAAI_bge-small-en-v1.5 \
  --max-local-candidates 6 \
  --max-section-bridge-candidates 6 \
  --max-semantic-bridge-candidates 6 \
  --context-judge-threshold 0.65 \
  --skip-synthesis
```

如果你想只跑单篇论文，直接指定 `--doc-id`：

```bash
source .venv/bin/activate
PYTHONPATH=experiments/deepeval_oe_test/vendor \
python experiments/qasper_synth_baseline/run_qasper_paragraph_synth.py \
  --split dev \
  --doc-id 1503.00841 \
  --local-embedding-model-path models/BAAI_bge-small-en-v1.5 \
  --max-contexts-per-document 2 \
  --max-local-candidates 6 \
  --max-section-bridge-candidates 6 \
  --max-semantic-bridge-candidates 6 \
  --context-judge-threshold 0.65 \
  --max-context-size 3 \
  --max-concurrent 1 \
  --include-expected-output
```

## 关键参数

- `--max-local-candidates`
  - 每篇文档最多保留多少个 `local_chain` 候选
- `--max-section-bridge-candidates`
  - 每篇文档最多保留多少个 `section_bridge` 候选
- `--max-semantic-bridge-candidates`
  - 每篇文档最多保留多少个 `semantic_bridge` 候选
- `--context-judge-threshold`
  - LLM context judge 的保留阈值
- `--top-k-related-docs`
  - 开启弱多文档模式；为每篇 anchor doc 找 top-k 相似论文
- `--max-cross-doc-bridge-candidates`
  - 每篇 anchor doc 最多生成多少个 `cross_doc_bridge`

## 输出

每次运行会写到：

`experiments/qasper_synth_baseline/runs/<run_name>/`

其中包括：

- `paragraph_chunks.jsonl`
- `filtered_paragraphs.jsonl`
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
  - 包含 selector 最终保留的 contexts，以及分析用硬特征：
    `source_doc_ids`
    `num_unique_sections`
    `is_cross_section`
    `is_same_section`
    `num_paragraphs`
    `max_section_distance`

## 环境变量

脚本会读取仓库根目录 `.env`，当前至少需要：

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `OPENAI_EVAL_MODEL`

当前验证通过的推荐组合是：

- `OPENAI_BASE_URL=https://timesniper.club`
- `OPENAI_EVAL_MODEL=claude-haiku-4-5`
- 本地 embedding 目录：`models/BAAI_bge-small-en-v1.5`

如果使用远程 embedding，默认模型是：

- `text-embedding-3-small`

但 `timesniper.club` 当前不提供 `deepeval` 支持的 OpenAI embedding 模型，因此推荐使用：

- `--local-embedding-model-path models/BAAI_bge-small-en-v1.5`

如果需要也可以通过 `--embedding-model` 覆盖远程 embedding 模型，或者通过 `--max-concurrent` 把生成并发压低到 `1` 以适配不稳定端点。

如果你想显式指定当前验证通过的配置，可以直接传：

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
  --max-contexts-per-document 2 \
  --max-context-size 3 \
  --max-goldens-per-context 1 \
  --max-concurrent 1 \
  --include-expected-output
```

## 弱多文档模式

当前已经支持一版弱多文档路径：

1. 先用 title + summary paragraph embedding 找相似论文
2. 每篇 anchor doc 只和 top-k 相似论文组成小组
3. 在原有 single-doc context 之外，增加 `cross_doc_bridge`

当前 `cross_doc_bridge` 支持的模式包括：

- `problem -> method`
- `method -> conclusion`
- `concept bridge`

推荐的最小 multi-doc 实验：

```bash
source .venv/bin/activate
PYTHONPATH=experiments/deepeval_oe_test/vendor \
python experiments/qasper_synth_baseline/run_qasper_paragraph_synth.py \
  --split dev \
  --max-docs 5 \
  --top-k-related-docs 2 \
  --max-cross-doc-bridge-candidates 2 \
  --local-embedding-model-path models/BAAI_bge-small-en-v1.5 \
  --max-contexts-per-document 4 \
  --max-local-candidates 2 \
  --max-section-bridge-candidates 2 \
  --max-semantic-bridge-candidates 2 \
  --context-judge-threshold 0.65 \
  --max-context-size 3 \
  --max-goldens-per-context 1 \
  --max-concurrent 1 \
  --include-expected-output
```

多文档时：

- `selected_contexts.jsonl` 里的 `source_doc_ids` 会显示参与 context 的文档集合
- `goldens.jsonl` 里的 `source_file` 会写成 `docA+docB`

## 当前状态

当前已经验证以下运行成功：

- `split=dev`
- `doc_id=1503.00841`
- run 目录：
  `experiments/qasper_synth_baseline/runs/dev_single_doc_timesniper_haiku_localbge/`

当前也已经验证新的结构化 context 前半段跑通：

- run 目录：
  `experiments/qasper_synth_baseline/runs/dev_single_doc_structured_ctx_smoke_v2/`

当前也已经验证新的结构化 context + synthesis 单文档完整跑通：

- run 目录：
  `experiments/qasper_synth_baseline/runs/dev_single_doc_structured_ctx_full_v2/`
