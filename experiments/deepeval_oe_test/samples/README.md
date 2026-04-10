# Linearrag Judge-Issue Sample

这个小样本专门用于复查 `linearrag` 中 judge 可能偏严的样本。

## IDs

文件：

`experiments/deepeval_oe_test/samples/linearrag_judge_issue_sample_ids.txt`

共 15 条：

- `oe-3`
- `oe-33`
- `oe-34`
- `oe-37`
- `oe-38`
- `oe-51`
- `oe-94`
- `oe-98`
- `oe-124`
- `oe-126`
- `oe-186`
- `oe-194`
- `oe-195`
- `oe-213`
- `oe-254`

## 用法

只跑这个小样本：

```bash
PYTHONPATH=experiments/deepeval_oe_test/vendor \
python3 experiments/deepeval_oe_test/run_deepeval_oe.py \
  --sources linearrag \
  --case-ids-file experiments/deepeval_oe_test/samples/linearrag_judge_issue_sample_ids.txt \
  --judge-model claude-haiku-4-5 \
  --output-dir experiments/deepeval_oe_test/runs_timesniper_linearrag_sample \
  --run-name judge_issue_sample
```
