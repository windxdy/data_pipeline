# GraphRAG-Bench 云服务器重建指南

这份文档记录了当前工作区里为了使用 GraphRAG-Bench 数据、评测工具和教材结构分析而实际做过的部署步骤。

适用场景：

- 云服务器会在退出后清空环境
- 你需要快速恢复 `GraphRAG-Bench` 的可用状态
- 你希望重新生成教材目录树、章节树、token 统计

## 1. 拉取仓库

```bash
cd /data/coding
git clone https://github.com/jeremycp3/GraphRAG-Bench.git
cd /data/coding/GraphRAG-Bench
```

## 2. 创建 Python 环境

这台机器上原生 `python3 -m venv` 因为缺少 `ensurepip` 失败过，因此这里使用 `virtualenv`。

```bash
python3 -m pip install --user virtualenv
/root/.local/bin/virtualenv /data/coding/GraphRAG-Bench/.venv
source /data/coding/GraphRAG-Bench/.venv/bin/activate
```

## 3. 安装依赖

轻量评测与数据处理依赖：

```bash
pip install -r /data/coding/GraphRAG-Bench/requirements-eval.txt
```

额外安装过的分析依赖：

```bash
pip install tiktoken
```

## 4. 下载数据集

```bash
cd /data/coding/GraphRAG-Bench
source .venv/bin/activate
python scripts/download_dataset.py --output-dir /data/coding/GraphRAG-Bench/data/GraphRAG-Bench
```

下载后本地会有：

- `data/GraphRAG-Bench/questions`
- `data/GraphRAG-Bench/textbooks`

下载脚本还会自动创建兼容别名：

- `data/GraphRAG-Bench/Question -> questions`
- `data/GraphRAG-Bench/Corpus -> textbooks`

## 5. 评测工具

当前仓库中的 [evaluator.py](/data/coding/GraphRAG-Bench/evaluator.py) 已被改成命令行可运行版本，支持：

- `--questions`
- `--predictions`
- `--output`
- `--model`
- `--api-key`

示例：

```bash
cd /data/coding/GraphRAG-Bench
source .venv/bin/activate
export OPENAI_API_KEY=你的key
python evaluator.py \
  --questions data/GraphRAG-Bench/Question \
  --predictions predictions \
  --output predictions/results.json \
  --model gpt-4o-mini
```

## 6. 生成教材文件树目录

这个文件只是 `textbooks` 目录下的文件树，不读取 `structured.json` 内容：

输出文件：

- `data/GraphRAG-Bench/catalog/textbooks_tree.json`

如果要重建，可运行：

```bash
python3 - <<'PY'
import json
from pathlib import Path

root = Path('/data/coding/GraphRAG-Bench/data/GraphRAG-Bench/textbooks')
out = Path('/data/coding/GraphRAG-Bench/data/GraphRAG-Bench/catalog/textbooks_tree.json')

def build_tree(path: Path):
    if path.is_dir():
        return {
            'type': 'directory',
            'name': path.name,
            'children': [build_tree(child) for child in sorted(path.iterdir(), key=lambda p: p.name)]
        }
    return {
        'type': 'file',
        'name': path.name
    }

payload = {
    'root': str(root),
    'textbooks': [build_tree(child) for child in sorted(root.iterdir(), key=lambda p: p.name) if child.is_dir()]
}

out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
print(out)
PY
```

## 7. 生成教材章节层级树

这个文件会读取每个 `textbook*/textbook*_structured.json`，只保留：

- `chapter`
- `section`
- `subsection`
- `subsubsection`

忽略 `content`。

输出文件：

- `data/GraphRAG-Bench/catalog/textbooks_catalog_tree.json`

如果要重建，可运行：

```bash
python3 - <<'PY'
import json
from pathlib import Path

root = Path('/data/coding/GraphRAG-Bench/data/GraphRAG-Bench/textbooks')
out = Path('/data/coding/GraphRAG-Bench/data/GraphRAG-Bench/catalog/textbooks_catalog_tree.json')

LEVELS = [
    ('chapter', 'chapters'),
    ('section', 'sections'),
    ('subsection', 'subsections'),
    ('subsubsection', 'subsubsections'),
]

def normalize(value):
    if value is None:
        return None
    value = str(value).strip()
    if not value or value.upper() == 'N/A':
        return None
    return value

def ensure_child(container, children_key, title):
    children = container.setdefault(children_key, [])
    for child in children:
        if child['title'] == title:
            return child
    child = {'title': title}
    children.append(child)
    return child

result = {
    'root': str(root),
    'textbooks': {}
}

for textbook_dir in sorted(p for p in root.iterdir() if p.is_dir()):
    structured_files = sorted(textbook_dir.glob('*_structured.json'))
    if not structured_files:
        continue

    structured_path = structured_files[0]
    data = json.loads(structured_path.read_text(encoding='utf-8'))

    tree = {
        'title': textbook_dir.name,
        'source_file': str(structured_path),
        'chapters': []
    }

    for item in data:
        node = tree
        for field, children_key in LEVELS:
            value = normalize(item.get(field))
            if value is None:
                break
            node = ensure_child(node, children_key, value)

    result['textbooks'][textbook_dir.name] = tree

out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(out)
PY
```

## 8. 统计 textbook1 叶子节点平均 token 数

当前统计口径：

- 文件：`data/GraphRAG-Bench/textbooks/textbook1/textbook1_structured.json`
- 叶子节点数：`152`
- tokenizer：`cl100k_base`
- 平均 token 数：`1744.9407894736842`

重建命令：

```bash
python3 - <<'PY'
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, '/data/coding/GraphRAG-Bench/.venv/lib/python3.10/site-packages')
import tiktoken

path = Path('/data/coding/GraphRAG-Bench/data/GraphRAG-Bench/textbooks/textbook1/textbook1_structured.json')
data = json.loads(path.read_text(encoding='utf-8'))
enc = tiktoken.get_encoding('cl100k_base')
lengths = [len(enc.encode(item.get('content', ''))) for item in data]

print({
    'leaf_count': len(lengths),
    'average_tokens': sum(lengths) / len(lengths),
    'median_tokens': statistics.median(lengths),
    'min_tokens': min(lengths),
    'max_tokens': max(lengths),
})
PY
```

## 9. 这次新增或修改过的关键文件

- [DEPLOY_CN.md](/data/coding/GraphRAG-Bench/DEPLOY_CN.md)
- [REBUILD_SERVER_CN.md](/data/coding/GraphRAG-Bench/REBUILD_SERVER_CN.md)
- [requirements-eval.txt](/data/coding/GraphRAG-Bench/requirements-eval.txt)
- [scripts/download_dataset.py](/data/coding/GraphRAG-Bench/scripts/download_dataset.py)
- [evaluator.py](/data/coding/GraphRAG-Bench/evaluator.py)
- [textbooks_tree.json](/data/coding/GraphRAG-Bench/data/GraphRAG-Bench/catalog/textbooks_tree.json)
- [textbooks_catalog_tree.json](/data/coding/GraphRAG-Bench/data/GraphRAG-Bench/catalog/textbooks_catalog_tree.json)

## 10. 建议备份的最小内容

如果你不想每次都重新生成，至少备份下面这些：

- `GraphRAG-Bench/requirements-eval.txt`
- `GraphRAG-Bench/scripts/download_dataset.py`
- `GraphRAG-Bench/evaluator.py`
- `GraphRAG-Bench/DEPLOY_CN.md`
- `GraphRAG-Bench/REBUILD_SERVER_CN.md`
- `GraphRAG-Bench/data/GraphRAG-Bench/catalog/`

如果你希望最省事，也可以直接备份整个：

- `/data/coding/GraphRAG-Bench`
