# GraphRAG-Bench 部署说明

这个仓库里真正和你当前需求直接相关的是两部分：

- 数据集下载
- `evaluator.py` 评测工具

`src/framework` 是完整 GraphRAG 方法实验框架，依赖很重，而且还依赖仓库中未完整包含的模块。若你的目标是先使用数据和官方评测方式，建议先走下面这条轻量部署路径。

## 1. 创建虚拟环境

```bash
cd /data/coding/GraphRAG-Bench
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-eval.txt
```

可选：使用 `.env` 保存评测所需环境变量，避免每次手动导出。

```bash
cd /data/coding/GraphRAG-Bench
cp .env.example .env
```

然后把 `.env` 里的 `OPENAI_API_KEY` 改成你自己的 key；如果你走 OpenAI 兼容中转站，也把 `OPENAI_BASE_URL` 一并填好。

## 2. 下载数据集

```bash
cd /data/coding/GraphRAG-Bench
source .venv/bin/activate
python scripts/download_dataset.py --output-dir data/GraphRAG-Bench
```

下载完成后，建议至少确认下面两个目录存在：

- `data/GraphRAG-Bench/Question`
- `data/GraphRAG-Bench/Corpus`

说明：

- Hugging Face 原始数据目录实际是小写的 `questions/` 和 `textbooks/`
- 下载脚本会自动创建兼容别名 `Question -> questions`、`Corpus -> textbooks`
- 所以下面两种路径都可以用

## 3. 准备模型输出目录

评测脚本期望的目录结构如下：

```text
predictions/
└── your_model_name/
    ├── GraphRAG-Bench_FB.json
    ├── GraphRAG-Bench_MC.json
    ├── GraphRAG-Bench_MS.json
    ├── GraphRAG-Bench_OE.json
    └── GraphRAG-Bench_TF.json
```

每个 JSON 文件应是一个以题号为 key 的对象，例如：

```json
{
  "0": {
    "prediction": "RATIONALE: ...\nANSWER: ..."
  }
}
```

## 4. 运行评测

```bash
cd /data/coding/GraphRAG-Bench
source .venv/bin/activate
export OPENAI_API_KEY=你的_OpenAI_API_Key
export OPENAI_BASE_URL=https://n.no.al/
python evaluator.py \
  --questions data/GraphRAG-Bench/Question \
  --predictions predictions \
  --output predictions/results.json \
  --model gpt-4o-mini
```

说明：

- `OPENAI_BASE_URL` 可选；如果你使用官方 OpenAI 接口，可以不设置。
- 若传入的是 `https://n.no.al/` 这种没有路径的地址，`evaluator.py` 会自动补成 `/v1`。
- `evaluator.py` 启动时会自动读取根目录 `.env`。

如果你只想先做最小连通性验证，建议先跑仓库自带的 smoke 样例：

```bash
cd /data/coding/GraphRAG-Bench
source .venv/bin/activate
python evaluator.py \
  --questions data/GraphRAG-Bench/Question \
  --predictions predictions/smoke_qwen35plus \
  --output predictions/results_smoke_qwen35plus.json \
  --model gpt-4o-mini
```

如果你当前还没有 `OPENAI_API_KEY`，也可以先做离线联调：

```bash
cd /data/coding/GraphRAG-Bench
source .venv/bin/activate
python evaluator.py \
  --questions data/GraphRAG-Bench/Question \
  --predictions predictions/_probe_linearrag_oe \
  --output predictions/results_offline_probe_linearrag_oe.json \
  --skip-llm-judge
```

说明：

- 这个模式会跳过所有 LLM judge 调用，用来验证目录结构、输入读取和本地可计算逻辑是否正常。
- `MC/TF/MS` 的答案分数仍会本地计算。
- `rationale` 与 `OE/FB` 的答案分数会被置为 `0`，因此不能替代正式评测。

## 5. 输出结果

评测结果会写入：

```text
predictions/results.json
```

里面包含：

- `total`
- `by_type`
- `by_topic`

## 说明

- `OE` 和 `FB` 的答案、所有题型的 rationale 评分都需要调用 OpenAI 模型。
- `MC` 和 `TF` 的答案本身用精确匹配。
- `MS` 用集合匹配规则，完全正确记 1，真子集记 0.5，否则 0。
