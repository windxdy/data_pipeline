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
  - 负责 paragraph 解析、规则粗筛、candidate context 生成
- `context_judge.py`
  - 负责对 candidate contexts 做 LLM 打分
- `context_selector.py`
  - 负责每篇文档的最终 context 选择与去重
- `run_qasper_paragraph_synth.py`
  - 负责串联整条 pipeline，并把 selected contexts 交给 DeepEval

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
  --max-context-size 3 \
  --max-concurrent 1 \
  --include-expected-output
```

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

## 当前状态

当前已经验证以下运行成功：

- `split=dev`
- `doc_id=1503.00841`
- run 目录：
  `experiments/qasper_synth_baseline/runs/dev_single_doc_timesniper_haiku_localbge/`

当前也已经验证新的结构化 context 前半段跑通：

- run 目录：
  `experiments/qasper_synth_baseline/runs/dev_single_doc_structured_ctx_smoke/`
