"""
Master analysis runner — runs all analysis scripts back to back for both
the base and fine-tuned models, storing results in a structured layout.

Output layout:
    runs/analysis_full/
      base/
        checkpoints_early/   analyze_checkpoints --every 2000 --max_step 10000
        checkpoints_full/    analyze_checkpoints --every 10000
        layers/              analyze_layers
        autoregressive/      analyze_autoregressive
        attention/           analyze_attention
        sampling_sweep/      sweep_sampling
      finetuned/
        layers/
        autoregressive/
        attention/
        sampling_sweep/
      comparison/            compare_models (base vs fine-tuned)
      logs/                  stdout+stderr per script invocation
      run_log.jsonl          machine-readable per-script result
      summary.txt            human-readable pass/fail + key metrics

Usage:
    # Full run (~3 hrs)
    python src/run_all_analysis.py

    # Quick test (~45 min, 100 samples)
    python src/run_all_analysis.py --quick

    # Skip FCD everywhere
    python src/run_all_analysis.py --skip_fcd

    # Force re-run even if output exists
    python src/run_all_analysis.py --force

    # Custom paths
    python src/run_all_analysis.py \\
        --base_run      runs/zinc_selfies_4x512 \\
        --finetuned_run runs/zinc_selfies_4x512_druglike \\
        --out_dir       runs/analysis_full
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────

# (tag, script, extra_args_fn, output_subdir, skip_if_exists_file)
# extra_args_fn receives the parsed args and returns a list of extra CLI args.

def _base_ckpt(args):      return str(Path(args.base_run) / "checkpoints" / "ckpt_best.pt")
def _ft_ckpt(args):        return str(Path(args.finetuned_run) / "checkpoints" / "ckpt_best.pt")
def _fcd_flag(args):       return ["--skip_fcd"] if args.skip_fcd else []
def _samples(args):        return ["--num_samples", str(args.num_samples)]
def _attn_mols(args):      return ["--num_molecules", str(args.attn_molecules)]


TASKS = [
    # ── Base model ────────────────────────────────────────────────────────────
    {
        "tag":        "checkpoints_early_base",
        "label":      "analyze_checkpoints  [base, every 2k, 0→10k]",
        "script":     "src/analyze_checkpoints.py",
        "extra_args": lambda a: [
            "--run_dir",  a.base_run,
            "--every",    "2000",
            "--max_step", "10000",
            "--out_dir",  str(Path(a.out_dir) / "base" / "checkpoints_early"),
            "--data_dir", a.data_dir,
        ] + _samples(a) + _fcd_flag(a),
        "done_file":  "base/checkpoints_early/checkpoint_evolution.json",
        "model":      "base",
        "checkpoints": "init, 2k, 4k, 6k, 8k, 10k",
    },
    {
        "tag":        "checkpoints_full_base",
        "label":      "analyze_checkpoints  [base, every 10k, full]",
        "script":     "src/analyze_checkpoints.py",
        "extra_args": lambda a: [
            "--run_dir",  a.base_run,
            "--every",    "10000",
            "--out_dir",  str(Path(a.out_dir) / "base" / "checkpoints_full"),
            "--data_dir", a.data_dir,
        ] + _samples(a) + _fcd_flag(a),
        "done_file":  "base/checkpoints_full/checkpoint_evolution.json",
        "model":      "base",
        "checkpoints": "init, 10k, 20k, 30k, 40k, 46k, best",
    },
    {
        "tag":        "layers_base",
        "label":      "analyze_layers       [base best ckpt + random init]",
        "script":     "src/analyze_layers.py",
        "extra_args": lambda a: [
            "--checkpoint", _base_ckpt(a),
            "--out_dir",    str(Path(a.out_dir) / "base" / "layers"),
            "--data_dir",   a.data_dir,
        ] + _samples(a) + _fcd_flag(a),
        "done_file":  "base/layers/layer_analysis.json",
        "model":      "base",
        "checkpoints": "ckpt_best.pt (+ random init generated internally)",
    },
    {
        "tag":        "autoregressive_base",
        "label":      "analyze_autoregressive [base best ckpt]",
        "script":     "src/analyze_autoregressive.py",
        "extra_args": lambda a: [
            "--checkpoint", _base_ckpt(a),
            "--out_dir",    str(Path(a.out_dir) / "base" / "autoregressive"),
            "--data_dir",   a.data_dir,
        ] + _samples(a) + _fcd_flag(a),
        "done_file":  "base/autoregressive/layerwise_autoregressive_metric_evolution.json",
        "model":      "base",
        "checkpoints": "ckpt_best.pt",
    },
    {
        "tag":        "attention_base",
        "label":      "analyze_attention    [base best ckpt]",
        "script":     "src/analyze_attention.py",
        "extra_args": lambda a: [
            "--checkpoint", _base_ckpt(a),
            "--out_dir",    str(Path(a.out_dir) / "base" / "attention"),
            "--data_dir",   a.data_dir,
        ] + _attn_mols(a),
        "done_file":  "base/attention/attention_analysis.json",
        "model":      "base",
        "checkpoints": "ckpt_best.pt",
    },
    {
        "tag":        "sweep_base",
        "label":      "sweep_sampling       [base best ckpt]",
        "script":     "src/sweep_sampling.py",
        "extra_args": lambda a: [
            "--checkpoint", _base_ckpt(a),
            "--out_dir",    str(Path(a.out_dir) / "base" / "sampling_sweep"),
            "--data_dir",   a.data_dir,
        ] + _samples(a),
        "done_file":  "base/sampling_sweep/sweep_results.json",
        "model":      "base",
        "checkpoints": "ckpt_best.pt",
    },

    # ── Fine-tuned model ──────────────────────────────────────────────────────
    {
        "tag":        "layers_finetuned",
        "label":      "analyze_layers       [finetuned best ckpt + random init]",
        "script":     "src/analyze_layers.py",
        "extra_args": lambda a: [
            "--checkpoint", _ft_ckpt(a),
            "--out_dir",    str(Path(a.out_dir) / "finetuned" / "layers"),
            "--data_dir",   a.data_dir,
        ] + _samples(a) + _fcd_flag(a),
        "done_file":  "finetuned/layers/layer_analysis.json",
        "model":      "finetuned",
        "checkpoints": "ckpt_best.pt (step 1300) + random init internally",
    },
    {
        "tag":        "autoregressive_finetuned",
        "label":      "analyze_autoregressive [finetuned best ckpt]",
        "script":     "src/analyze_autoregressive.py",
        "extra_args": lambda a: [
            "--checkpoint", _ft_ckpt(a),
            "--out_dir",    str(Path(a.out_dir) / "finetuned" / "autoregressive"),
            "--data_dir",   a.data_dir,
        ] + _samples(a) + _fcd_flag(a),
        "done_file":  "finetuned/autoregressive/layerwise_autoregressive_metric_evolution.json",
        "model":      "finetuned",
        "checkpoints": "ckpt_best.pt (step 1300)",
    },
    {
        "tag":        "attention_finetuned",
        "label":      "analyze_attention    [finetuned best ckpt]",
        "script":     "src/analyze_attention.py",
        "extra_args": lambda a: [
            "--checkpoint", _ft_ckpt(a),
            "--out_dir",    str(Path(a.out_dir) / "finetuned" / "attention"),
            "--data_dir",   a.data_dir,
        ] + _attn_mols(a),
        "done_file":  "finetuned/attention/attention_analysis.json",
        "model":      "finetuned",
        "checkpoints": "ckpt_best.pt (step 1300)",
    },
    {
        "tag":        "sweep_finetuned",
        "label":      "sweep_sampling       [finetuned best ckpt]",
        "script":     "src/sweep_sampling.py",
        "extra_args": lambda a: [
            "--checkpoint", _ft_ckpt(a),
            "--out_dir",    str(Path(a.out_dir) / "finetuned" / "sampling_sweep"),
            "--data_dir",   a.data_dir,
        ] + _samples(a),
        "done_file":  "finetuned/sampling_sweep/sweep_results.json",
        "model":      "finetuned",
        "checkpoints": "ckpt_best.pt (step 1300)",
    },

    # ── Cross-model comparison ────────────────────────────────────────────────
    {
        "tag":        "compare",
        "label":      "compare_models       [base vs finetuned]",
        "script":     "src/compare_models.py",
        "extra_args": lambda a: [
            "--base",        _base_ckpt(a),
            "--finetuned",   _ft_ckpt(a),
            "--out_dir",     str(Path(a.out_dir) / "comparison"),
            "--data_dir",    a.data_dir,
        ] + _samples(a),
        "done_file":  "comparison/comparison.json",
        "model":      "both",
        "checkpoints": "base ckpt_best.pt  vs  finetuned ckpt_best.pt (step 1300)",
    },
]


# ── Runner ────────────────────────────────────────────────────────────────────

def run_task(task, args, out_dir, log_dir):
    tag       = task["tag"]
    script    = task["script"]
    extra     = task["extra_args"](args)
    done_file = out_dir / task["done_file"]
    log_file  = log_dir / f"{tag}.txt"

    # Skip if already done (unless --force)
    if done_file.exists() and not args.force:
        print(f"  SKIP (already done) — {done_file}")
        return {"status": "skipped", "duration_s": 0.0, "log": str(log_file)}

    cmd = [sys.executable, script] + extra
    print(f"  CMD: {' '.join(cmd)}")

    t0 = time.time()
    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"}

    with open(log_file, "w") as lf:
        lf.write(f"CMD: {' '.join(cmd)}\n")
        lf.write(f"Started: {datetime.now().isoformat()}\n")
        lf.write("=" * 70 + "\n\n")
        result = subprocess.run(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=env,
        )

    duration = time.time() - t0
    status   = "ok" if result.returncode == 0 else f"FAILED (exit {result.returncode})"

    with open(log_file, "a") as lf:
        lf.write(f"\n\nFinished: {datetime.now().isoformat()}\n")
        lf.write(f"Exit code: {result.returncode}\n")
        lf.write(f"Duration: {duration:.1f}s\n")

    return {
        "status":     status,
        "duration_s": round(duration, 1),
        "log":        str(log_file),
        "exit_code":  result.returncode,
    }


# ── Summary ───────────────────────────────────────────────────────────────────

def write_summary(task_results, tasks, out_dir):
    lines = [
        "=" * 78,
        "ANALYSIS RUN SUMMARY",
        f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 78,
        "",
        f"{'#':<3} {'Tag':<35} {'Model':<10} {'Status':<20} {'Time':>8}",
        "-" * 78,
    ]

    total_ok = total_fail = total_skip = 0
    for i, (task, res) in enumerate(zip(tasks, task_results), 1):
        status = res["status"]
        dur    = f"{res['duration_s']:.0f}s" if res["duration_s"] else "-"
        lines.append(
            f"{i:<3} {task['tag']:<35} {task['model']:<10} {status:<20} {dur:>8}"
        )
        if status == "ok":          total_ok   += 1
        elif status == "skipped":   total_skip += 1
        else:                       total_fail += 1

    lines += [
        "-" * 78,
        f"  Passed: {total_ok}   Failed: {total_fail}   Skipped: {total_skip}",
        "",
        "Checkpoint coverage:",
    ]
    for task in tasks:
        lines.append(f"  {task['tag']:<35} {task['checkpoints']}")

    lines += [
        "",
        "Output directories:",
        f"  Base model     : {out_dir / 'base'}",
        f"  Fine-tuned     : {out_dir / 'finetuned'}",
        f"  Comparison     : {out_dir / 'comparison'}",
        f"  Logs           : {out_dir / 'logs'}",
        f"  run_log.jsonl  : {out_dir / 'run_log.jsonl'}",
    ]

    summary = "\n".join(lines)
    print("\n" + summary)
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
    print(f"\nSaved -> {out_dir / 'summary.txt'}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_run",      default="runs/zinc_selfies_4x512")
    parser.add_argument("--finetuned_run", default="runs/zinc_selfies_4x512_druglike")
    parser.add_argument("--out_dir",       default="runs/analysis_full")
    parser.add_argument("--data_dir",      default="data/processed")
    parser.add_argument("--num_samples",   type=int, default=500,
                        help="Molecules per checkpoint (default 500)")
    parser.add_argument("--attn_molecules",type=int, default=10,
                        help="Molecules for attention analysis (default 10)")
    parser.add_argument("--skip_fcd",      action="store_true", default=True,
                        help="Skip FCD during pipeline (default: True). "
                             "Run compute_fcd_posthoc.py afterwards instead.")
    parser.add_argument("--quick",         action="store_true",
                        help="Use 100 samples + 5 attention molecules (fast test)")
    parser.add_argument("--force",         action="store_true",
                        help="Re-run even if output already exists")
    parser.add_argument("--only",          nargs="+", default=None,
                        help="Run only tasks matching these tags (e.g. --only layers_base sweep_base)")
    args = parser.parse_args()

    if args.quick:
        args.num_samples    = 100
        args.attn_molecules = 5
        print("Quick mode: 100 samples, 5 attention molecules")

    out_dir  = Path(args.out_dir)
    log_dir  = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Validate checkpoint paths
    for label, path in [("base",      _base_ckpt(args)),
                        ("finetuned", _ft_ckpt(args))]:
        if not Path(path).exists():
            print(f"ERROR: {label} checkpoint not found: {path}")
            sys.exit(1)

    # Filter tasks if --only specified
    tasks = TASKS
    if args.only:
        tasks = [t for t in TASKS if t["tag"] in args.only]
        if not tasks:
            print(f"ERROR: no tasks matched {args.only}")
            print(f"Available tags: {[t['tag'] for t in TASKS]}")
            sys.exit(1)

    total = len(tasks)
    print(f"\n{'='*60}")
    print(f"FULL ANALYSIS PIPELINE")
    print(f"{'='*60}")
    print(f"Base model     : {args.base_run}")
    print(f"Fine-tuned     : {args.finetuned_run}")
    print(f"Output dir     : {out_dir}")
    print(f"Samples        : {args.num_samples}")
    print(f"Skip FCD       : {args.skip_fcd}")
    print(f"Force re-run   : {args.force}")
    print(f"Tasks          : {total}")
    print()

    print("Checkpoint coverage:")
    for i, t in enumerate(tasks, 1):
        print(f"  {i:>2}. {t['label']}")
        print(f"      checkpoints: {t['checkpoints']}")
    print()

    run_log   = []
    task_results = []
    wall_start = time.time()

    for i, task in enumerate(tasks, 1):
        print(f"\n[{i}/{total}] {task['label']}")
        print(f"        script : {task['script']}")
        print(f"        ckpts  : {task['checkpoints']}")

        res = run_task(task, args, out_dir, log_dir)
        task_results.append(res)

        elapsed = time.time() - wall_start
        icon    = "✓" if res["status"] == "ok" else \
                  "–" if res["status"] == "skipped" else "✗"
        print(f"  {icon} {res['status']}  ({res['duration_s']:.0f}s)  "
              f"[wall {elapsed/60:.1f} min]")
        if res["status"].startswith("FAILED"):
            print(f"  ! See log: {res['log']}")

        entry = {
            "task":       task["tag"],
            "label":      task["label"],
            "model":      task["model"],
            "checkpoints": task["checkpoints"],
            "script":     task["script"],
            **res,
        }
        run_log.append(entry)

        # Append to JSONL as we go (crash-safe)
        with open(out_dir / "run_log.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")

    total_wall = time.time() - wall_start
    print(f"\nTotal wall time: {total_wall/60:.1f} min")

    write_summary(task_results, tasks, out_dir)


if __name__ == "__main__":
    main()
