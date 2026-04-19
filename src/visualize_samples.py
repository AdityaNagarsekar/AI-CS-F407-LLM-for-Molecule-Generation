"""
Visualise generated molecules from a samples file (one SELFIES per line).

Saves a 2D grid PNG and optionally a 3D SDF file.

Usage:
    python src/visualize_samples.py \
        --samples runs/zinc_selfies_4x512/samples_mid.txt \
        --n 16 \
        --sort qed \
        --out_dir runs/zinc_selfies_4x512/plots
"""
import argparse
import random
import sys
from pathlib import Path

import selfies as sf
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem import QED as QEDModule
from rdkit.Chem.Draw import rdMolDraw2D
from IPython.display import SVG

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_entries(samples_path: str, n: int, sort_by: str | None, seed: int) -> list[dict]:
    lines = [l.strip() for l in Path(samples_path).read_text().splitlines() if l.strip()]
    print(f"Read {len(lines):,} SELFIES from {samples_path}")

    random.seed(seed)
    random.shuffle(lines)

    entries = []
    for sf_str in lines:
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


def mol_to_svg_str(mol, w: int = 280, h: int = 220) -> str:
    d = rdMolDraw2D.MolDraw2DSVG(w, h)
    d.DrawMolecule(mol)
    d.FinishDrawing()
    svg = d.GetDrawingText()
    if svg.startswith("<?xml"):
        svg = svg[svg.index("<svg"):]
    return svg


def save_grid_svg(entries: list[dict], out_path: Path, cols: int = 4,
                  cell_w: int = 280, cell_h: int = 220, label_h: int = 28) -> None:
    rows   = (len(entries) + cols - 1) // cols
    grid_w = cols * cell_w
    grid_h = rows * (cell_h + label_h)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{grid_w}" height="{grid_h}">'
    ]
    for i, e in enumerate(entries):
        row, col = divmod(i, cols)
        x = col * cell_w
        y = row * (cell_h + label_h)
        svg = mol_to_svg_str(e["mol"], cell_w, cell_h)
        svg = svg.replace("<svg ", f'<svg x="{x}" y="{y}" ', 1)
        parts.append(svg)
        legend = f"QED={e['qed']:.2f}  MW={e['mw']:.0f}  logP={e['logp']:.1f}"
        parts.append(
            f'<text x="{x + cell_w // 2}" y="{y + cell_h + 18}" '
            f'text-anchor="middle" font-size="11" font-family="monospace" fill="#333">'
            f'{legend}</text>'
        )
    parts.append("</svg>")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.with_suffix(".svg").write_text("".join(parts))
    print(f"Saved 2D grid ({len(entries)} molecules) -> {out_path.with_suffix('.svg')}")

    # Also try saving as PNG via cairosvg if available, silently skip if not
    try:
        import cairosvg
        cairosvg.svg2png(url=str(out_path.with_suffix(".svg")), write_to=str(out_path))
        print(f"Saved PNG -> {out_path}")
    except Exception:
        pass  # SVG is sufficient; open in browser or Jupyter


def save_3d_sdf(entries: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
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
    parser.add_argument("--samples", required=True, help="Path to samples file (one SELFIES per line)")
    parser.add_argument("--n", type=int, default=16, help="Number of molecules to show")
    parser.add_argument("--sort", choices=["qed", "mw", "logp"], default=None,
                        help="Sort by property (default: random)")
    parser.add_argument("--out_dir", default=None,
                        help="Output directory (default: same directory as samples file)")
    parser.add_argument("--no_3d", action="store_true", help="Skip 3D SDF generation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    entries = load_entries(args.samples, args.n, args.sort, args.seed)
    if not entries:
        print("No valid molecules found.")
        return

    print_table(entries)

    samples_path = Path(args.samples)
    out_dir = Path(args.out_dir) if args.out_dir else samples_path.parent
    stem = samples_path.stem
    tag = f"{stem}_{'sorted_' + args.sort if args.sort else 'random'}_n{len(entries)}"

    save_grid_svg(entries, out_dir / f"{tag}_2d.png")

    if not args.no_3d:
        save_3d_sdf(entries, out_dir / f"{tag}_3d.sdf")


if __name__ == "__main__":
    main()
