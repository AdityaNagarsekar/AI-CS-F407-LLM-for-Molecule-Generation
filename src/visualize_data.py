"""
Visualise molecules from the processed training data.

Saves a 2D grid image and (optionally) a 3D mol-block for each molecule.

Usage:
    python src/visualize_data.py                        # 12 random training mols
    python src/visualize_data.py --split val --n 20     # 20 random val mols
    python src/visualize_data.py --indices 0 5 10 99    # specific indices
    python src/visualize_data.py --sort qed             # top-N by QED
    python src/visualize_data.py --sort mw              # top-N by MW
    python src/visualize_data.py --sort logp            # top-N by logP
"""
import argparse
import random
import sys
from pathlib import Path

import selfies as sf
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Draw
from rdkit.Chem import QED as QEDModule

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_molecules(data_dir: str, split: str, indices: list[int] | None, n: int, sort_by: str | None, seed: int):
    path = Path(data_dir) / f"{split}_selfies.txt"
    all_selfies = [s for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    print(f"Loaded {len(all_selfies):,} SELFIES from {path}")

    # Convert to RDKit mols
    entries = []
    pool = all_selfies if indices is None else [all_selfies[i] for i in indices if i < len(all_selfies)]
    if indices is None and sort_by is None:
        random.seed(seed)
        random.shuffle(pool)
        pool = pool[:min(n * 3, len(pool))]  # oversample to account for failures

    for sf_str in pool:
        try:
            smi = sf.decoder(sf_str)
            mol = Chem.MolFromSmiles(smi)
        except Exception:
            mol = None
        if mol is None:
            continue
        entries.append({
            "selfies": sf_str,
            "smiles":  Chem.MolToSmiles(mol, canonical=True),
            "mol":     mol,
            "qed":     QEDModule.qed(mol),
            "mw":      Descriptors.MolWt(mol),
            "logp":    Descriptors.MolLogP(mol),
        })

    if sort_by == "qed":
        entries.sort(key=lambda e: e["qed"], reverse=True)
    elif sort_by == "mw":
        entries.sort(key=lambda e: e["mw"], reverse=True)
    elif sort_by == "logp":
        entries.sort(key=lambda e: e["logp"], reverse=True)

    return entries[:n]


def save_grid(entries: list[dict], out_path: Path, cols: int = 4) -> None:
    mols    = [e["mol"] for e in entries]
    legends = [
        f"QED={e['qed']:.2f}  MW={e['mw']:.0f}\nlogP={e['logp']:.1f}"
        for e in entries
    ]
    img = Draw.MolsToGridImage(
        mols,
        molsPerRow=cols,
        subImgSize=(320, 270),
        legends=legends,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path))
    print(f"Saved 2D grid ({len(entries)} molecules) -> {out_path}")


def save_3d_sdf(entries: list[dict], out_path: Path) -> None:
    writer = Chem.SDWriter(str(out_path))
    n_ok = 0
    for e in entries:
        mol_h = Chem.AddHs(e["mol"])
        if AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3()) != 0:
            continue
        AllChem.MMFFOptimizeMolecule(mol_h)
        mol_h.SetProp("SMILES", e["smiles"])
        mol_h.SetProp("QED",    f"{e['qed']:.4f}")
        mol_h.SetProp("MW",     f"{e['mw']:.2f}")
        mol_h.SetProp("logP",   f"{e['logp']:.4f}")
        writer.write(mol_h)
        n_ok += 1
    writer.close()
    print(f"Saved 3D SDF ({n_ok}/{len(entries)} conformers) -> {out_path}")


def print_table(entries: list[dict]) -> None:
    print(f"\n{'#':>3}  {'QED':>5}  {'MW':>7}  {'logP':>6}  SMILES")
    print("-" * 80)
    for i, e in enumerate(entries):
        print(f"{i:>3}  {e['qed']:>5.3f}  {e['mw']:>7.1f}  {e['logp']:>6.2f}  {e['smiles'][:50]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--n", type=int, default=12, help="Number of molecules to show")
    parser.add_argument("--indices", type=int, nargs="+", default=None,
                        help="Specific dataset indices (overrides --n and --sort)")
    parser.add_argument("--sort", choices=["qed", "mw", "logp"], default=None,
                        help="Sort by property (shows top-N)")
    parser.add_argument("--out_dir", default="data/visualizations")
    parser.add_argument("--no_3d", action="store_true", help="Skip 3D SDF generation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    entries = load_molecules(
        args.data_dir, args.split, args.indices, args.n, args.sort, args.seed
    )
    if not entries:
        print("No valid molecules found.")
        return

    print_table(entries)

    out_dir = Path(args.out_dir)
    tag = f"{args.split}_{'sorted_' + args.sort if args.sort else 'random'}_n{len(entries)}"
    save_grid(entries, out_dir / f"{tag}_2d.png")

    if not args.no_3d:
        save_3d_sdf(entries, out_dir / f"{tag}_3d.sdf")


if __name__ == "__main__":
    main()
