"""
Preprocess raw SMILES: sanitize with RDKit, deduplicate, convert to SELFIES,
split into train/val/test, and save.

Usage:
    python src/preprocess.py \
        --input data/raw/zinc_smiles.txt \
        --output_dir data/processed \
        --max_len 120 \
        --max_samples 500000
"""
import argparse
import random
import sys
from pathlib import Path

import selfies as sf
from rdkit import Chem, RDLogger

# Suppress RDKit's noisy sanitization warnings printed to stderr.
RDLogger.DisableLog("rdApp.*")

# Allow running as `python src/preprocess.py` from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def smiles_to_selfies(smi: str) -> str | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    # Canonicalize before encoding so that two SMILES for the same molecule
    # (e.g. "CCO" and "OCC") produce identical SELFIES and are deduplicated.
    canonical = Chem.MolToSmiles(mol, canonical=True)
    try:
        return sf.encoder(canonical)
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to raw SMILES file (one SMILES per line)")
    parser.add_argument("--output_dir", default="data/processed")
    parser.add_argument("--max_len", type=int, default=120, help="Max SELFIES length in symbols")
    parser.add_argument("--max_samples", type=int, default=None, help="Cap on number of input SMILES to process")
    parser.add_argument("--val_frac", type=float, default=0.1)
    parser.add_argument("--test_frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading SMILES from {args.input} ...")
    lines = Path(args.input).read_text(encoding="utf-8").splitlines()
    smiles = []
    for line in lines:
        parts = line.strip().split()
        if parts and parts[0].lower() != "smiles":
            smiles.append(parts[0])

    if args.max_samples:
        smiles = smiles[: args.max_samples]

    print(f"Converting {len(smiles)} SMILES to SELFIES ...")
    selfies_list: list[str] = []
    seen: set[str] = set()
    n_invalid = 0
    n_long = 0
    for smi in smiles:
        sf_str = smiles_to_selfies(smi)
        if sf_str is None:
            n_invalid += 1
            continue
        if sf_str in seen:
            continue
        n_symbols = len(list(sf.split_selfies(sf_str)))
        if n_symbols > args.max_len:
            n_long += 1
            continue
        seen.add(sf_str)
        selfies_list.append(sf_str)

    print(f"  Invalid/unparseable: {n_invalid}")
    print(f"  Too long (>{args.max_len} symbols): {n_long}")
    print(f"  Valid, unique SELFIES: {len(selfies_list)}")

    random.seed(args.seed)
    random.shuffle(selfies_list)

    n = len(selfies_list)
    n_val = int(n * args.val_frac)
    n_test = int(n * args.test_frac)
    n_train = n - n_val - n_test

    splits = {
        "train": selfies_list[:n_train],
        "val": selfies_list[n_train : n_train + n_val],
        "test": selfies_list[n_train + n_val :],
    }

    for split, data in splits.items():
        path = out_dir / f"{split}_selfies.txt"
        path.write_text("\n".join(data), encoding="utf-8")
        print(f"  Saved {len(data):>7,} SELFIES -> {path}")


if __name__ == "__main__":
    main()
