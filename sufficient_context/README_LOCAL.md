# GraphRAG-Bench Integration

这个目录包含两部分内容：

- 上游 `sufficientcontext` 仓库的 README 和资源文件
- 本地补充的可执行脚本 [`evaluator.py`](/data/coding/GraphRAG-Bench/sufficient_context/evaluator.py)，用于把论文里的 `Sufficient Context` prompt 直接跑在 question-context 对上

## 环境

建议直接复用仓库根目录的 `.venv`：

```bash
./.venv/bin/pip install -r sufficient_context/requirements.txt
```

环境变量与主仓库 evaluator 保持一致：

```bash
OPENAI_API_KEY=...
OPENAI_BASE_URL=...
OPENAI_EVAL_MODEL=gpt-4o-mini
```

也支持单独设置：

```bash
SUFFICIENT_CONTEXT_MODEL=gpt-4o-mini
```

## 输入格式

支持 `.jsonl` 或 `.json` 列表，默认会自动寻找这些字段：

- question: `question` / `Question` / `query`
- context: `context` / `contexts` / `references` / `docs`
- timestamp: `timestamp` / `date` / `query_time`

最小样例：

```jsonl
{"question":"Who wrote Hamlet?","context":"Hamlet is a tragedy written by William Shakespeare.","timestamp":"2024-01-01"}
```

## 用法

```bash
./.venv/bin/python sufficient_context/evaluator.py \
  --input sufficient_context/sample.jsonl \
  --output sufficient_context/sample.out.jsonl \
  --model gpt-4o-mini
```

输出会在原始字段基础上追加：

- `sufficient_context`: `0` / `1` / `null`
- `sufficient_context_explanation`
- `sufficient_context_model`
- `sufficient_context_raw_response`

如果任务中断，可以加 `--resume` 从已有输出继续跑。
