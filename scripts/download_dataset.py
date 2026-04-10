import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def parse_args():
    parser = argparse.ArgumentParser(description="Download GraphRAG-Bench dataset from Hugging Face.")
    parser.add_argument(
        "--repo-id",
        default="jeremycp3/GraphRAG-Bench",
        help="Hugging Face dataset repo id",
    )
    parser.add_argument(
        "--output-dir",
        default="data/GraphRAG-Bench",
        help="Local directory where the dataset will be downloaded",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Optional Hugging Face token for authenticated downloads",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=str(output_dir),
        local_dir_use_symlinks=False,
        token=args.token,
    )

    compat_links = {
        "Question": "questions",
        "Corpus": "textbooks",
    }
    for alias, target in compat_links.items():
        alias_path = output_dir / alias
        if not alias_path.exists():
            alias_path.symlink_to(target)

    print(f"Dataset downloaded to: {output_dir}")


if __name__ == "__main__":
    main()
