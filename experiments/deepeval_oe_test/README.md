# DeepEval OE Test

这个子目录用来对 OE 结果做一版 DeepEval RAG generation 评估，当前接了三项指标：

- `AnswerRelevancyMetric`
- `FaithfulnessMetric`
- `GEval(name="Correctness")`

默认输入就是你指定的这三份文件：

- `baseline/LinearRAG/results/0405_gpt4o/OE/linearrag/latest/OE_generation.json`
- `analysis_outputs/agentic_oe_qwen35plus_relabel_v1/agentic_oe_qwen35plus_oe_merged_analysis.json`
- `data/GraphRAG-Bench/questions/OE.jsonl`

## 运行

如果系统环境里已经装了依赖：

```bash
python3 experiments/deepeval_oe_test/run_deepeval_oe.py --limit 5
```

如果想直接复用这个子目录下的本地依赖：

```bash
PYTHONPATH=experiments/deepeval_oe_test/vendor \
python3 experiments/deepeval_oe_test/run_deepeval_oe.py --limit 5
```

评估会读取仓库根目录 `.env` 中的：

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `OPENAI_EVAL_MODEL`

也可以手动覆盖：

```bash
PYTHONPATH=experiments/deepeval_oe_test/vendor \
python3 experiments/deepeval_oe_test/run_deepeval_oe.py \
  --limit 0 \
  --judge-model gpt-4o-mini \
  --api-key "$OPENAI_API_KEY" \
  --base-url "$OPENAI_BASE_URL"
```

如果要直接评估一个已经同时包含 `question`、`retrieved_chunks`、
`gold_answer`、`pred_answer` 的单文件 JSON，可以这样跑：

```bash
PYTHONPATH=experiments/deepeval_oe_test/vendor \
python3 experiments/deepeval_oe_test/run_deepeval_oe.py \
  --sources linearrag \
  --linearrag-single-json baseline/LinearRAG/results/0405_gpt4o/biocdqa/linearrag/latest/BioCDQA_generation.json \
  --limit 2 \
  --judge-model claude-haiku-4-5 \
  --api-key "$OPENAI_API_KEY" \
  --base-url "$OPENAI_BASE_URL"
```

如果要直接评估一个 agentic 单文件 JSON，并使用：

- `generated_answer` 作为 `actual_output`
- `generated_evidence` 作为 `retrieval_context`
- `ideal_answer` 作为 `expected_output`

可以这样跑：

```bash
PYTHONPATH=experiments/deepeval_oe_test/vendor \
python3 experiments/deepeval_oe_test/run_deepeval_oe.py \
  --sources analysis \
  --analysis-single-json analysis_outputs/biocdqa/agentic/analysis.json \
  --limit 2 \
  --judge-model claude-haiku-4-5 \
  --api-key "$OPENAI_API_KEY" \
  --base-url "$OPENAI_BASE_URL"
```

如果要把 `linearrag` 和 `analysis` 这两个 BioCDQA 文件一起跑，并且：

- 后台运行，尽量避免 VSCode 断连导致中断
- 每评完若干 case 就写一次 checkpoint
- 中断后用同一个 `run_name` 继续

可以直接启动：

```bash
OPENAI_API_KEY="..." OPENAI_BASE_URL="https://timesniper.club" \
bash experiments/deepeval_oe_test/launch_biocdqa_pair.sh \
  --run-name biocdqa_pair_full_20260407 \
  --judge-model claude-haiku-4-5 \
  --limit 0 \
  --save-every 1
```

启动后会在对应目录生成：

- `batch_runner.log`
- `job.pid`
- `job_status.txt`
- `resume_command.sh`

例如：

`experiments/deepeval_oe_test/runs/biocdqa_pair_full_20260407/`

如果任务中断，重新执行同一个 `run_name` 的命令即可继续；或者直接运行目录里生成的 `resume_command.sh`。

## 输出

运行结果会写到：

`experiments/deepeval_oe_test/runs/<run_name>/`

每个 source 会生成三份文件：

- `*_summary.json`
- `*_cases.json`
- `*_report.md`
