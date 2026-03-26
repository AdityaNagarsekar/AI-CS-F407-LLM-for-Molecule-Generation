import argparse
from pathlib import Path

from .tokenizer import SmilesTokenizer


def read_smiles(input_dir: str) -> list[str]:
    smiles = []
    for path in sorted(Path(input_dir).glob("*.smi")):
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts and parts[0].lower() != "smiles":
                smiles.append(parts[0])
    if not smiles:
        raise ValueError("no SMILES found")
    return smiles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--output-dir", default="tokenizer/artifacts")
    args = parser.parse_args()
    SmilesTokenizer(args.vocab_size).train_from_smiles_list(read_smiles(args.input_dir)).save(args.output_dir)


if __name__ == "__main__":
    main()
