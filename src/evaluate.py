"""
Evaluate generated molecules against the README metrics:
    Validity, Uniqueness, Novelty, QED, MW, logP, Tanimoto diversity,
    Scaffold novelty, FCD (Fréchet ChemNet Distance).

Usage:
    python src/evaluate.py \
        --samples runs/zinc_selfies_8x512/samples.txt \
        --train_data data/processed/train_selfies.txt

Output:
    eval_log.jsonl in the same directory as --samples
"""
import argparse
import json
import random
import sys
from pathlib import Path

import selfies as sf
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem import QED as QEDModule
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.DataStructs import BulkTanimotoSimilarity

try:
    import fcd as fcd_lib
    _FCD_AVAILABLE = True
except ImportError:
    _FCD_AVAILABLE = False

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ── Helpers ────────────────────────────────────────────────────────────────

def selfies_to_mol(selfies_str: str):
    try:
        smi = sf.decoder(selfies_str)
        return Chem.MolFromSmiles(smi)
    except Exception:
        return None


def canonical_smiles(mol) -> str:
    return Chem.MolToSmiles(mol, canonical=True)


def murcko_scaffold(mol) -> str:
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))
    except Exception:
        return ""


def compute_fcd(gen_smiles: list[str], ref_smiles: list[str], n_ref: int = 10_000) -> float | None:
    """
    Fréchet ChemNet Distance between generated and reference SMILES.
    Lower is better (0 = identical distributions).
    Returns None if fcd is not installed or inputs are too small.

    n_ref caps the reference set size — FCD is expensive and 10k samples is
    sufficient to estimate the training distribution accurately.
    """
    if not _FCD_AVAILABLE:
        return None
    gen = [s for s in gen_smiles if s]
    ref = random.sample(ref_smiles, min(n_ref, len(ref_smiles))) if ref_smiles else []
    if len(gen) < 2 or len(ref) < 2:
        return None
    try:
        return float(fcd_lib.get_fcd(gen, ref))
    except Exception as e:
        print(f"  FCD computation failed: {e}")
        return None


def compute_diversity(fps: list, n_pairs: int = 10_000) -> float:
    """Mean pairwise Tanimoto dissimilarity (1 - similarity) over random pairs."""
    if len(fps) < 2:
        return 0.0
    indices = list(range(len(fps)))
    random.shuffle(indices)
    sample = indices[: min(1000, len(indices))]
    sims: list[float] = []
    for i in sample:
        others = [fps[j] for j in indices if j != i][:100]
        if others:
            sims.extend(BulkTanimotoSimilarity(fps[i], others))
    return 1.0 - (sum(sims) / len(sims)) if sims else 0.0


# ── Main ───────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", required=True, help="Generated SELFIES file, one per line")
    parser.add_argument("--train_data", required=True, help="Training SELFIES file for novelty/scaffold checks")
    parser.add_argument("--out_file", default=None, help="Output JSON path (default: <samples_dir>/eval_log.jsonl)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    samples_path = Path(args.samples)
    out_path = Path(args.out_file) if args.out_file else samples_path.parent / "eval_log.jsonl"

    generated = [s for s in samples_path.read_text(encoding="utf-8").splitlines() if s.strip()]
    train_selfies = [s for s in Path(args.train_data).read_text(encoding="utf-8").splitlines() if s.strip()]
    print(f"Evaluating {len(generated):,} generated molecules ...")

    # ── Validity ────────────────────────────────────────────────────────────
    mols = []
    for sf_str in generated:
        mol = selfies_to_mol(sf_str)
        if mol is not None:
            mols.append(mol)

    validity = len(mols) / len(generated) if generated else 0.0
    print(f"Validity  : {validity:.4f}  ({len(mols):,}/{len(generated):,})")

    # ── Uniqueness ──────────────────────────────────────────────────────────
    canon_smi = [canonical_smiles(m) for m in mols]
    unique_smi = set(canon_smi)
    uniqueness = len(unique_smi) / len(mols) if mols else 0.0
    print(f"Uniqueness: {uniqueness:.4f}  ({len(unique_smi):,} unique)")

    # ── Novelty ─────────────────────────────────────────────────────────────
    print("Computing novelty (converting training SELFIES to SMILES) ...")
    train_smi: set[str] = set()
    for sf_str in train_selfies:
        mol = selfies_to_mol(sf_str)
        if mol is not None:
            train_smi.add(canonical_smiles(mol))

    novel_smi = unique_smi - train_smi
    novelty = len(novel_smi) / len(unique_smi) if unique_smi else 0.0
    print(f"Novelty   : {novelty:.4f}  ({len(novel_smi):,} novel)")

    # ── Property distributions ───────────────────────────────────────────────
    qed_vals, mw_vals, logp_vals = [], [], []
    for mol in mols:
        try:
            qed_vals.append(QEDModule.qed(mol))
            mw_vals.append(Descriptors.MolWt(mol))
            logp_vals.append(Descriptors.MolLogP(mol))
        except Exception:
            pass

    mean_qed = sum(qed_vals) / len(qed_vals) if qed_vals else 0.0
    mean_mw = sum(mw_vals) / len(mw_vals) if mw_vals else 0.0
    mean_logp = sum(logp_vals) / len(logp_vals) if logp_vals else 0.0
    print(f"QED       : {mean_qed:.4f}")
    print(f"MW        : {mean_mw:.1f} Da")
    print(f"logP      : {mean_logp:.2f}")

    # ── Tanimoto diversity ───────────────────────────────────────────────────
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, radius=2, nBits=2048) for m in mols]
    diversity = compute_diversity(fps)
    print(f"Diversity : {diversity:.4f}  (Tanimoto)")

    # ── Scaffold novelty ─────────────────────────────────────────────────────
    gen_scaffolds = {murcko_scaffold(m) for m in mols}
    print("Computing scaffold novelty ...")
    train_scaffolds: set[str] = set()
    for sf_str in train_selfies[:50_000]:
        mol = selfies_to_mol(sf_str)
        if mol is not None:
            train_scaffolds.add(murcko_scaffold(mol))

    novel_scaffolds = gen_scaffolds - train_scaffolds
    scaffold_novelty = len(novel_scaffolds) / len(gen_scaffolds) if gen_scaffolds else 0.0
    print(f"Scaffold novelty: {scaffold_novelty:.4f}")

    # ── FCD ──────────────────────────────────────────────────────────────────
    fcd_score = None
    if _FCD_AVAILABLE:
        print("Computing FCD (this downloads ChemNet weights on first run) ...")
        ref_smiles_list = list(train_smi)   # already computed above
        fcd_score = compute_fcd(list(unique_smi), ref_smiles_list)
        if fcd_score is not None:
            print(f"FCD       : {fcd_score:.4f}  (lower = closer to training distribution)")
        else:
            print("FCD       : skipped (too few samples)")
    else:
        print("FCD       : skipped (pip install fcd to enable)")

    # ── Save results ─────────────────────────────────────────────────────────
    results = {
        "n_generated": len(generated),
        "n_valid": len(mols),
        "n_unique": len(unique_smi),
        "n_novel": len(novel_smi),
        "validity": validity,
        "uniqueness": uniqueness,
        "novelty": novelty,
        "mean_qed": mean_qed,
        "mean_mw": mean_mw,
        "mean_logp": mean_logp,
        "tanimoto_diversity": diversity,
        "scaffold_novelty": scaffold_novelty,
        "fcd": fcd_score,
        # Raw distributions for plotting
        "qed_values": qed_vals,
        "mw_values": mw_vals,
        "logp_values": logp_vals,
    }

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nResults saved -> {out_path}")


if __name__ == "__main__":
    main()
