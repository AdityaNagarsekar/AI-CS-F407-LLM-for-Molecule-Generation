import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    script_dir = str(Path(__file__).resolve().parent)
    repo_root = str(Path(__file__).resolve().parents[1])
    if script_dir in sys.path:
        sys.path.remove(script_dir)
    sys.path.insert(0, repo_root)
    from tokenizer.tokenizer import SmilesTokenizer
else:
    from .tokenizer import SmilesTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", "--input-dir", dest="data_dir", required=True)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--output-dir", default="tokenizer/artifacts")
    parser.add_argument("--max_files", type=int, default=None)
    parser.add_argument("--max_lines_per_file", type=int, default=None)
    args = parser.parse_args()
    (
        SmilesTokenizer(args.vocab_size)
        .train_from_folder(
            args.data_dir,
            max_files=args.max_files,
            max_lines_per_file=args.max_lines_per_file,
        )
        .save(args.output_dir)
    )


if __name__ == "__main__":
    main()
