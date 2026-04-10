# Qasper Paragraph Synth Baseline

这个目录提供一版面向 Qasper 的基础 pipeline：

- 不改 `deepeval` 源码
- 不使用 `generate_goldens_from_docs()` 的默认 token chunking
- 直接把 Qasper `nested.jsonl` 里的 paragraph 当成 chunk 单元
- 复刻 `deepeval` 的大致 context 构造逻辑：
  - 候选采样
  - critic 评分
  - seed 选择
  - embedding 相似检索
  - context 组装
- 最后调用 `generate_goldens_from_contexts()`

## 运行方式

建议优先复用仓库根目录的 `.venv`，并把 `deepeval` vendor 目录挂到 `PYTHONPATH`：

```bash
source .venv/bin/activate
PYTHONPATH=experiments/deepeval_oe_test/vendor \
python experiments/qasper_synth_baseline/run_qasper_paragraph_synth.py \
  --split dev \
  --max-docs 5 \
  --max-contexts-per-document 2 \
  --max-context-size 3 \
  --max-goldens-per-context 1 \
  --include-expected-output
```

如果你想先只看 paragraph 和 context 构造，不调用 synthesizer：

```bash
source .venv/bin/activate
PYTHONPATH=experiments/deepeval_oe_test/vendor \
python experiments/qasper_synth_baseline/run_qasper_paragraph_synth.py \
  --split dev \
  --max-docs 5 \
  --skip-synthesis
```

如果你想只跑单篇论文，直接指定 `--doc-id`：

```bash
source .venv/bin/activate
PYTHONPATH=experiments/deepeval_oe_test/vendor \
python experiments/qasper_synth_baseline/run_qasper_paragraph_synth.py \
  --split dev \
  --doc-id 1503.00841 \
  --max-contexts-per-document 2 \
  --max-context-size 3 \
  --include-expected-output
```

## 输出

每次运行会写到：

`experiments/qasper_synth_baseline/runs/<run_name>/`

其中包括：

- `paragraph_chunks.jsonl`
- `contexts.jsonl`
- `goldens.jsonl`
- `summary.json`

## 环境变量

脚本会读取仓库根目录 `.env`，当前至少需要：

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `OPENAI_EVAL_MODEL`

默认 embedding model 是：

- `text-embedding-3-small`

如果需要可以通过 `--embedding-model` 覆盖。

如果你想显式指定和 `deepeval_oe_test` 一样的 judge 配置，也可以直接传：

```bash
source .venv/bin/activate
PYTHONPATH=experiments/deepeval_oe_test/vendor \
python experiments/qasper_synth_baseline/run_qasper_paragraph_synth.py \
  --split dev \
  --doc-id 1503.00841 \
  --judge-model claude-haiku-4-5 \
  --base-url https://timesniper.club \
  --api-key "$OPENAI_API_KEY" \
  --skip-synthesis
```
