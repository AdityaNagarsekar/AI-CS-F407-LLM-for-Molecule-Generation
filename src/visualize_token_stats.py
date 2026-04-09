"""
Compare generated SELFIES against the training split at the token level.

Produces:
    token_length_stats.png  — top-token frequency comparison + length distribution
    token_length_stats.json — raw summary statistics for reuse

Usage:
    python src/visualize_token_stats.py \
        --samples runs/imported_model/samples.txt \
        --train_data runs/imported_model/processed/train_selfies.txt \
        --out_dir runs/imported_model/plots/token_stats
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import selfies as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_selfies(path: str) -> list[str]:
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def count_tokens_and_lengths(selfies_list: list[str]) -> tuple[Counter, list[int]]:
    token_counts: Counter[str] = Counter()
    lengths: list[int] = []
    for sf_str in selfies_list:
        tokens = list(sf.split_selfies(sf_str))
        token_counts.update(tokens)
        lengths.append(len(tokens))
    return token_counts, lengths


def summarise_lengths(lengths: list[int]) -> dict[str, float]:
    if not lengths:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    sorted_lengths = sorted(lengths)
    n = len(sorted_lengths)
    mid = n // 2
    if n % 2 == 0:
        median = 0.5 * (sorted_lengths[mid - 1] + sorted_lengths[mid])
    else:
        median = float(sorted_lengths[mid])
    return {
        "mean": sum(sorted_lengths) / n,
        "median": median,
        "min": float(sorted_lengths[0]),
        "max": float(sorted_lengths[-1]),
    }


def top_tokens(train_counts: Counter, sample_counts: Counter, top_k: int) -> list[str]:
    combined = train_counts + sample_counts
    return [token for token, _ in combined.most_common(top_k)]


def plot_stats(
    train_counts: Counter,
    sample_counts: Counter,
    train_lengths: list[int],
    sample_lengths: list[int],
    tokens: list[str],
    out_path: Path,
) -> None:
    train_total = sum(train_counts.values()) or 1
    sample_total = sum(sample_counts.values()) or 1
    train_freqs = [train_counts[t] / train_total for t in tokens]
    sample_freqs = [sample_counts[t] / sample_total for t in tokens]

    fig, axes = plt.subplots(2, 1, figsize=(15, 10), height_ratios=[1.2, 1.0])

    # Top-token comparison
    x = list(range(len(tokens)))
    width = 0.38
    axes[0].bar([i - width / 2 for i in x], train_freqs, width=width, label="train", color="steelblue")
    axes[0].bar([i + width / 2 for i in x], sample_freqs, width=width, label="generated", color="darkorange")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(tokens, rotation=75, ha="right", fontsize=9)
    axes[0].set_ylabel("Relative frequency")
    axes[0].set_title("Top SELFIES token frequencies: train vs generated")
    axes[0].legend()

    # Length distribution
    max_len = max(train_lengths + sample_lengths) if (train_lengths or sample_lengths) else 1
    bins = range(0, max_len + 2)
    axes[1].hist(
        train_lengths,
        bins=bins,
        weights=[1 / len(train_lengths)] * len(train_lengths) if train_lengths else None,
        alpha=0.6,
        label="train",
        color="steelblue",
    )
    axes[1].hist(
        sample_lengths,
        bins=bins,
        weights=[1 / len(sample_lengths)] * len(sample_lengths) if sample_lengths else None,
        alpha=0.6,
        label="generated",
        color="darkorange",
    )
    axes[1].set_xlabel("SELFIES length (tokens)")
    axes[1].set_ylabel("Fraction of molecules")
    axes[1].set_title("SELFIES length distribution")
    axes[1].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", required=True, help="Generated SELFIES file, one molecule per line")
    parser.add_argument("--train_data", required=True, help="Training SELFIES file for comparison")
    parser.add_argument("--out_dir", default=None, help="Output directory (default: <samples_dir>/plots/token_stats)")
    parser.add_argument("--top_k", type=int, default=20, help="Number of top SELFIES tokens to compare")
    args = parser.parse_args()

    samples_path = Path(args.samples)
    out_dir = Path(args.out_dir) if args.out_dir else samples_path.parent / "plots" / "token_stats"
    out_dir.mkdir(parents=True, exist_ok=True)

    generated = load_selfies(args.samples)
    train_selfies = load_selfies(args.train_data)

    print(f"Loaded {len(train_selfies):,} training SELFIES and {len(generated):,} generated SELFIES")

    train_counts, train_lengths = count_tokens_and_lengths(train_selfies)
    sample_counts, sample_lengths = count_tokens_and_lengths(generated)
    tokens = top_tokens(train_counts, sample_counts, args.top_k)

    plot_stats(
        train_counts,
        sample_counts,
        train_lengths,
        sample_lengths,
        tokens,
        out_dir / "token_length_stats.png",
    )

    summary = {
        "n_train": len(train_selfies),
        "n_generated": len(generated),
        "top_tokens": tokens,
        "train_length_stats": summarise_lengths(train_lengths),
        "generated_length_stats": summarise_lengths(sample_lengths),
        "train_token_frequencies": {t: train_counts[t] / max(sum(train_counts.values()), 1) for t in tokens},
        "generated_token_frequencies": {t: sample_counts[t] / max(sum(sample_counts.values()), 1) for t in tokens},
    }
    summary_path = out_dir / "token_length_stats.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved -> {summary_path}")


if __name__ == "__main__":
    main()
