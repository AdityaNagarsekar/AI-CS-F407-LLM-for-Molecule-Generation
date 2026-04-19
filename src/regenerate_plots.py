"""
Regenerate all metric plots from saved JSON files after FCD has been
computed post-hoc by compute_fcd_posthoc.py.

Re-runs only the plotting code — no model loading or molecule generation.

Usage:
    python src/regenerate_plots.py
    python src/regenerate_plots.py --analysis_dir runs/analysis_full
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analyze_checkpoints import plot_evolution, plot_property_evolution
from src.analyze_layers import (
    plot_layer_evolution,
    plot_comparison,
    plot_entropy,
)
from src.analyze_autoregressive import (
    plot_layer_metrics as plot_autoregressive_metrics,
    plot_entropy_heatmap,
    plot_entropy_curves,
)
from src.sweep_sampling import (
    plot_heatmaps,
    plot_line,
    write_summary,
)
from src.compare_models import plot_distributions, plot_metrics_bar


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_json(path):
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def section(name):
    print(f"\n{'─'*60}")
    print(f"  {name}")
    print(f"{'─'*60}")


# ── Per-analysis regenerators ─────────────────────────────────────────────────

def regen_checkpoints(ckpt_dir):
    ckpt_dir = Path(ckpt_dir)
    data = load_json(ckpt_dir / "checkpoint_evolution_full.json")
    if data is None:
        print(f"  SKIP — no checkpoint_evolution_full.json in {ckpt_dir}")
        return

    # plot_evolution only reads r["step"], r["label"], r["metrics"]
    plot_evolution(data, ckpt_dir)

    # plot_property_evolution needs qed_values/mw_values/logp_values in metrics
    has_dists = any("qed_values" in r.get("metrics", {}) for r in data)
    if has_dists:
        plot_property_evolution(data, ckpt_dir)


def regen_layers(layers_dir):
    layers_dir = Path(layers_dir)
    data = load_json(layers_dir / "layer_analysis_full.json")
    if data is None:
        print(f"  SKIP — no layer_analysis_full.json in {layers_dir}")
        return

    best = data["best_checkpoint"]
    init = data["random_init"]

    plot_layer_evolution(best, "Best Checkpoint", layers_dir)
    plot_layer_evolution(init, "Random Init",     layers_dir)
    plot_comparison(best, init, layers_dir)

    # Entropy plot (doesn't change with FCD, but cheap to redo)
    entropy_best = {r["n_layers"]: r["entropy"]
                    for r in best if r.get("entropy") is not None}
    entropy_init = {r["n_layers"]: r["entropy"]
                    for r in init if r.get("entropy") is not None}
    if entropy_best and entropy_init:
        plot_entropy(entropy_best, entropy_init, layers_dir)


def regen_autoregressive(auto_dir):
    auto_dir = Path(auto_dir)
    data = load_json(auto_dir / "layerwise_autoregressive_metric_evolution.json")
    if data is None:
        print(f"  SKIP — no layerwise_autoregressive_metric_evolution.json in {auto_dir}")
        return

    # layer_summary: [{layer, metrics: {...}}]
    results = data["layer_summary"]
    plot_autoregressive_metrics(results, auto_dir)

    # Entropy plots (int keys, step keys)
    raw = data.get("entropy_by_layer_step", {})
    if raw:
        entropy_by_layer_step = {
            int(k): {int(s): v for s, v in steps.items()}
            for k, steps in raw.items()
        }
        plot_entropy_heatmap(entropy_by_layer_step, auto_dir)
        plot_entropy_curves(entropy_by_layer_step,  auto_dir)


def regen_sweep(sweep_dir):
    sweep_dir = Path(sweep_dir)
    data = load_json(sweep_dir / "sweep_results.json")
    if data is None:
        print(f"  SKIP — no sweep_results.json in {sweep_dir}")
        return

    # Reconstruct results dict keyed by (temp, top_p) floats
    results = {}
    temperatures_set, top_ps_set = set(), set()
    for key, metrics in data.items():
        # key format: "temp=0.7_top_p=0.9"
        temp_part, topp_part = key.split("_top_p=")
        temp  = float(temp_part.replace("temp=", ""))
        top_p = float(topp_part)
        results[(temp, top_p)] = metrics
        temperatures_set.add(temp)
        top_ps_set.add(top_p)

    temperatures = sorted(temperatures_set)
    top_ps       = sorted(top_ps_set)

    plot_heatmaps(results, temperatures, top_ps, sweep_dir)

    plot_line(results,
              fixed_param="top_p",      fixed_values=top_ps,
              vary_values=temperatures,  vary_label="Temperature",
              fixed_label="top_p",      out_dir=sweep_dir,
              fname="line_temperature.png")

    plot_line(results,
              fixed_param="temperature", fixed_values=temperatures,
              vary_values=top_ps,        vary_label="top_p",
              fixed_label="temp",        out_dir=sweep_dir,
              fname="line_top_p.png")

    write_summary(results, temperatures, top_ps, sweep_dir)


def regen_comparison(comp_dir):
    comp_dir = Path(comp_dir)
    data = load_json(comp_dir / "comparison.json")
    if data is None:
        print(f"  SKIP — no comparison.json in {comp_dir}")
        return

    base = data["base"]
    ft   = data["finetuned"]

    # metrics_bar only needs scalar keys
    plot_metrics_bar(base, ft, comp_dir / "metrics_bar.png")

    # distributions needs raw per-molecule lists
    if all(k in base for k in ("qed", "sa", "mw", "logp")):
        plot_distributions(base, ft, comp_dir / "distributions.png")
    else:
        print("  NOTE: raw distribution lists not in comparison.json — "
              "distributions.png not regenerated")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis_dir", default="runs/analysis_full",
                        help="Root output directory produced by run_all_analysis.py")
    args = parser.parse_args()

    base_dir = Path(args.analysis_dir)

    print("=" * 60)
    print("REGENERATING PLOTS FROM JSON (with FCD patched in)")
    print(f"analysis_dir: {base_dir}")
    print("=" * 60)

    tasks = [
        ("Checkpoints early — base",
         lambda: regen_checkpoints(base_dir / "base/checkpoints_early")),
        ("Checkpoints full  — base",
         lambda: regen_checkpoints(base_dir / "base/checkpoints_full")),
        ("Layers            — base",
         lambda: regen_layers(base_dir / "base/layers")),
        ("Autoregressive    — base",
         lambda: regen_autoregressive(base_dir / "base/autoregressive")),
        ("Sampling sweep    — base",
         lambda: regen_sweep(base_dir / "base/sampling_sweep")),
        ("Layers            — finetuned",
         lambda: regen_layers(base_dir / "finetuned/layers")),
        ("Autoregressive    — finetuned",
         lambda: regen_autoregressive(base_dir / "finetuned/autoregressive")),
        ("Sampling sweep    — finetuned",
         lambda: regen_sweep(base_dir / "finetuned/sampling_sweep")),
        ("Comparison        — base vs finetuned",
         lambda: regen_comparison(base_dir / "comparison")),
    ]

    ok, skipped, failed = 0, 0, 0
    for name, fn in tasks:
        section(name)
        try:
            fn()
            ok += 1
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback; traceback.print_exc()
            failed += 1

    print(f"\n{'='*60}")
    print(f"Done — {ok} ok, {skipped} skipped, {failed} failed")
    print("=" * 60)


if __name__ == "__main__":
    main()
