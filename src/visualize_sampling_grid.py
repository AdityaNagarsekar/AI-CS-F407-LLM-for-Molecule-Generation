"""
Compare multiple temperature / top-p settings for one checkpoint.

For each setting, this script:
  1. samples molecules from the model,
  2. computes lightweight quality metrics,
  3. writes per-setting samples + metrics,
  4. renders a heatmap dashboard across settings.

Usage:
    python src/visualize_sampling_grid.py \
        --checkpoint runs/imported_model/checkpoints/ckpt_best.pt \
        --data_dir runs/imported_model/processed \
        --train_data runs/imported_model/processed/train_selfies.txt \
        --out_dir runs/imported_model/plots/sampling_grid \
        --temperatures 0.7 1.0 1.3 \
        --top_ps 0.8 0.9 0.95 \
        --num_samples 40
"""
import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import selfies as sf
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem import QED as QEDModule

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import canonical_smiles, compute_diversity
from src.model.transformer_lm import TransformerLM
from src.utils import load_vocab, set_seed

RDLogger.DisableLog("rdApp.*")


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model_and_vocab(checkpoint: str, data_dir: str, device: str):
    ckpt = torch.load(checkpoint, map_location=device)
    cfg = ckpt["config"]
    vocab = load_vocab(data_dir)
    token_to_id = {t: i for i, t in enumerate(vocab)}
    model = TransformerLM(
        vocab_size=len(vocab),
        d_model=cfg["model"]["d_model"],
        n_heads=cfg["model"]["n_heads"],
        n_layers=cfg["model"]["n_layers"],
        ffn_dim=cfg["model"]["ffn_dim"],
        max_seq_len=cfg["model"]["max_seq_len"],
        dropout=0.0,
        pad_id=token_to_id["<PAD>"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, vocab, token_to_id, cfg


def load_train_smiles(train_data: str) -> set[str]:
    train_smiles: set[str] = set()
    lines = [line.strip() for line in Path(train_data).read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Preparing novelty reference from {len(lines):,} training SELFIES ...")
    for sf_str in lines:
        try:
            smi = sf.decoder(sf_str)
            mol = Chem.MolFromSmiles(smi)
        except Exception:
            mol = None
        if mol is not None:
            train_smiles.add(canonical_smiles(mol))
    print(f"Reference SMILES: {len(train_smiles):,}")
    return train_smiles


def generate_samples(
    model: TransformerLM,
    vocab: list[str],
    bos_id: int,
    eos_id: int,
    special_ids: set[int],
    max_new_tokens: int,
    device: str,
    temperature: float,
    top_p: float,
    num_samples: int,
) -> list[str]:
    samples: list[str] = []
    for _ in range(num_samples):
        ids = model.generate(
            bos_id=bos_id,
            eos_id=eos_id,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            device=device,
        )
        tokens = [vocab[tok_id] for tok_id in ids if tok_id not in special_ids]
        samples.append("".join(tokens))
    return samples


def evaluate_setting(samples: list[str], train_smiles: set[str]) -> dict[str, float]:
    valid_mols = []
    lengths: list[int] = []
    for sf_str in samples:
        try:
            lengths.append(len(list(sf.split_selfies(sf_str))))
            smi = sf.decoder(sf_str)
            mol = Chem.MolFromSmiles(smi)
        except Exception:
            mol = None
        if mol is not None:
            valid_mols.append(mol)

    canon_smi = [canonical_smiles(m) for m in valid_mols]
    unique_smi = set(canon_smi)
    novel_smi = unique_smi - train_smiles

    qed_vals, mw_vals, logp_vals = [], [], []
    for mol in valid_mols:
        try:
            qed_vals.append(QEDModule.qed(mol))
            mw_vals.append(Descriptors.MolWt(mol))
            logp_vals.append(Descriptors.MolLogP(mol))
        except Exception:
            pass

    fps = [AllChem.GetMorganFingerprintAsBitVect(m, radius=2, nBits=2048) for m in valid_mols]

    return {
        "validity": len(valid_mols) / len(samples) if samples else 0.0,
        "uniqueness": len(unique_smi) / len(valid_mols) if valid_mols else 0.0,
        "novelty": len(novel_smi) / len(unique_smi) if unique_smi else 0.0,
        "mean_qed": sum(qed_vals) / len(qed_vals) if qed_vals else 0.0,
        "diversity": compute_diversity(fps) if fps else 0.0,
        "mean_length": sum(lengths) / len(lengths) if lengths else 0.0,
        "mean_mw": sum(mw_vals) / len(mw_vals) if mw_vals else 0.0,
        "mean_logp": sum(logp_vals) / len(logp_vals) if logp_vals else 0.0,
        "n_samples": len(samples),
        "n_valid": len(valid_mols),
        "n_unique": len(unique_smi),
        "n_novel": len(novel_smi),
    }


def plot_dashboard(results: dict[tuple[float, float], dict[str, float]], temperatures: list[float], top_ps: list[float], out_path: Path) -> None:
    metric_specs = [
        ("validity", "Validity", "viridis"),
        ("uniqueness", "Uniqueness", "viridis"),
        ("novelty", "Novelty", "viridis"),
        ("mean_qed", "Mean QED", "viridis"),
        ("diversity", "Diversity", "viridis"),
        ("mean_length", "Mean length", "magma"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for ax, (metric, title, cmap) in zip(axes, metric_specs):
        grid = [
            [results[(temp, top_p)][metric] for top_p in top_ps]
            for temp in temperatures
        ]
        im = ax.imshow(grid, aspect="auto", cmap=cmap)
        ax.set_xticks(range(len(top_ps)))
        ax.set_xticklabels([f"{p:.2f}" for p in top_ps])
        ax.set_yticks(range(len(temperatures)))
        ax.set_yticklabels([f"{t:.2f}" for t in temperatures])
        ax.set_xlabel("top_p")
        ax.set_ylabel("temperature")
        ax.set_title(title)

        for i, temp in enumerate(temperatures):
            for j, top_p in enumerate(top_ps):
                value = results[(temp, top_p)][metric]
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8, color="white")

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Sampling comparison dashboard", fontsize=14)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", required=True, help="Directory containing matching vocab.json")
    parser.add_argument("--train_data", required=True, help="Matching training SELFIES file for novelty reference")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.7, 1.0, 1.3])
    parser.add_argument("--top_ps", type=float, nargs="+", default=[0.8, 0.9, 0.95])
    parser.add_argument("--num_samples", type=int, default=40, help="Samples per setting")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    random.seed(args.seed)

    device = pick_device()
    print(f"Device: {device}")

    model, vocab, token_to_id, cfg = load_model_and_vocab(args.checkpoint, args.data_dir, device)
    bos_id = token_to_id["<BOS>"]
    eos_id = token_to_id["<EOS>"]
    special_ids = {token_to_id.get(t) for t in ("<PAD>", "<BOS>", "<EOS>", "<UNK>")}
    max_new_tokens = cfg.get("generation", {}).get("max_new_tokens", cfg["model"]["max_seq_len"])

    run_dir = Path(args.checkpoint).parents[1]
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "plots" / "sampling_grid"
    sample_dir = out_dir / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    train_smiles = load_train_smiles(args.train_data)

    results: dict[tuple[float, float], dict[str, float]] = {}
    for temp in args.temperatures:
        for top_p in args.top_ps:
            print(f"Sampling temperature={temp:.2f}, top_p={top_p:.2f} ...")
            samples = generate_samples(
                model,
                vocab,
                bos_id,
                eos_id,
                special_ids,
                max_new_tokens,
                device,
                temp,
                top_p,
                args.num_samples,
            )
            sample_path = sample_dir / f"samples_t{temp:.2f}_p{top_p:.2f}.txt"
            sample_path.write_text("\n".join(samples), encoding="utf-8")

            metrics = evaluate_setting(samples, train_smiles)
            metrics["temperature"] = temp
            metrics["top_p"] = top_p
            results[(temp, top_p)] = metrics
            print(
                f"  validity={metrics['validity']:.3f} | uniqueness={metrics['uniqueness']:.3f} "
                f"| novelty={metrics['novelty']:.3f} | qed={metrics['mean_qed']:.3f}"
            )

    serialisable = [
        results[(temp, top_p)]
        for temp in args.temperatures
        for top_p in args.top_ps
    ]
    metrics_path = out_dir / "sampling_grid_metrics.json"
    metrics_path.write_text(json.dumps(serialisable, indent=2), encoding="utf-8")
    print(f"Saved -> {metrics_path}")

    plot_dashboard(results, args.temperatures, args.top_ps, out_dir / "sampling_grid_dashboard.png")


if __name__ == "__main__":
    main()
