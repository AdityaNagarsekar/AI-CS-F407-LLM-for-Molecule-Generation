"""
Filter processed SELFIES splits to drug-like molecules and write a new
data directory suitable for fine-tuning.

Criteria (all must pass):
    QED  >= --min_qed     (default 0.6)
    SA   <= --max_sa      (default 4.0,  scale 1=easy .. 10=hard)
    Lipinski Rule of 5:
        MW   < 500 Da
        logP <= 5
        HBD  <= 5
        HBA  <= 10

Output: data/processed_druglike/  with train/val/test_selfies.txt + vocab.json
        (vocab is copied unchanged — same token set as the pretrained model)

Usage:
    python src/filter_druglike.py
    python src/filter_druglike.py --min_qed 0.7 --max_sa 3.5
    python src/filter_druglike.py --data_dir data/processed --out_dir data/processed_druglike
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import selfies as sf
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski
from rdkit.Chem import QED as QEDModule

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from rdkit.Contrib.SA_Score import sascorer
    _SA_AVAILABLE = True
except ImportError:
    _SA_AVAILABLE = False
    print("WARNING: SA_Score not available — SA filter will be skipped.")


def selfies_to_mol(s: str):
    try:
        return Chem.MolFromSmiles(sf.decoder(s))
    except Exception:
        return None


def is_druglike(mol, min_qed: float, max_sa: float) -> bool:
    try:
        mw   = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd  = Lipinski.NumHDonors(mol)
        hba  = Lipinski.NumHAcceptors(mol)
        qed  = QEDModule.qed(mol)
    except Exception:
        return False

    if qed < min_qed:
        return False
    if mw >= 500 or logp > 5 or hbd > 5 or hba > 10:
        return False
    if _SA_AVAILABLE and max_sa is not None:
        try:
            sa = sascorer.calculateScore(mol)
            if sa is None or sa > max_sa:
                return False
        except Exception:
            pass
    return True


def filter_split(path: Path, min_qed: float, max_sa: float) -> tuple[list[str], dict]:
    selfies_list = [s for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    total = len(selfies_list)

    kept = []
    stats = {"total": total, "invalid": 0, "qed_fail": 0, "lipinski_fail": 0,
             "sa_fail": 0, "kept": 0}

    for s in selfies_list:
        mol = selfies_to_mol(s)
        if mol is None:
            stats["invalid"] += 1
            continue

        try:
            mw   = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            hbd  = Lipinski.NumHDonors(mol)
            hba  = Lipinski.NumHAcceptors(mol)
            qed  = QEDModule.qed(mol)
        except Exception:
            stats["invalid"] += 1
            continue

        if qed < min_qed:
            stats["qed_fail"] += 1
            continue
        if mw >= 500 or logp > 5 or hbd > 5 or hba > 10:
            stats["lipinski_fail"] += 1
            continue
        if _SA_AVAILABLE and max_sa is not None:
            try:
                sa = sascorer.calculateScore(mol)
                if sa is None or sa > max_sa:
                    stats["sa_fail"] += 1
                    continue
            except Exception:
                pass

        kept.append(s)

    stats["kept"] = len(kept)
    return kept, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--out_dir",  default="data/processed_druglike")
    parser.add_argument("--min_qed",  type=float, default=0.6,
                        help="Minimum QED score (0–1, higher = more drug-like)")
    parser.add_argument("--max_sa",   type=float, default=4.0,
                        help="Maximum SA score (1=easy, 10=hard synthesis). "
                             "Ignored if SA_Score is unavailable.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Filter: QED >= {args.min_qed}  |  SA <= {args.max_sa}  |  Lipinski Ro5")
    print(f"Source: {data_dir}  ->  {out_dir}\n")

    total_kept = 0
    for split in ("train", "val", "test"):
        src = data_dir / f"{split}_selfies.txt"
        if not src.exists():
            print(f"  {split}: not found, skipping")
            continue

        print(f"  Filtering {split} ...")
        kept, stats = filter_split(src, args.min_qed, args.max_sa)

        dst = out_dir / f"{split}_selfies.txt"
        dst.write_text("\n".join(kept), encoding="utf-8")

        pct = 100 * stats["kept"] / stats["total"] if stats["total"] else 0
        print(f"    {stats['total']:>7,} -> {stats['kept']:>7,} kept  ({pct:.1f}%)")
        print(f"    invalid={stats['invalid']}  qed_fail={stats['qed_fail']}  "
              f"lipinski_fail={stats['lipinski_fail']}  sa_fail={stats['sa_fail']}")
        total_kept += stats["kept"]

    # Copy vocab unchanged — fine-tuning reuses the pretrained token embeddings,
    # so the vocab (and therefore token IDs) must stay identical.
    vocab_src = data_dir / "vocab.json"
    if vocab_src.exists():
        shutil.copy(vocab_src, out_dir / "vocab.json")
        print(f"\n  Copied vocab.json ({vocab_src} -> {out_dir / 'vocab.json'})")

    print(f"\nDone. Total kept: {total_kept:,}")
    print(f"\nTo fine-tune, update configs/finetune.yaml:")
    print(f"  training:")
    print(f"    data_dir: {out_dir}")
    print(f"\nThen run:")
    print(f"  python src/train.py \\")
    print(f"    --config configs/finetune.yaml \\")
    print(f"    --run_name zinc_selfies_4x512_druglike \\")
    print(f"    --resume runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \\")
    print(f"    --reset_lr")


if __name__ == "__main__":
    main()
