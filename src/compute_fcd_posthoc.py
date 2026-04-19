"""
Compute FCD (Fréchet ChemNet Distance) post-hoc for all saved sample files
produced by the analysis pipeline.

Finds every samples_*.txt / molecules_*.txt / autoregressive_layer_*.txt file
under --analysis_dir, computes FCD against the training distribution, and
patches the result into the corresponding JSON file.

Usage:
    python src/compute_fcd_posthoc.py
    python src/compute_fcd_posthoc.py --analysis_dir runs/analysis_full
    python src/compute_fcd_posthoc.py --n_ref 10000
"""
import argparse
import json
import random
import sys
from pathlib import Path

import selfies as sf
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import fcd as fcd_lib
    _FCD_AVAILABLE = True
except ImportError:
    print("ERROR: fcd not installed. Run: pip install fcd")
    sys.exit(1)


# ── Helpers ───────────────────────────────────────────────────────────────────

def selfies_to_smiles(s):
    try:
        smi = sf.decoder(s)
        mol = Chem.MolFromSmiles(smi)
        if mol:
            return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        pass
    return None


def compute_fcd(gen_smiles, ref_smiles, n_ref):
    gen = [s for s in gen_smiles if s]
    ref = random.sample(ref_smiles, min(n_ref, len(ref_smiles)))
    if len(gen) < 2 or len(ref) < 2:
        return None
    try:
        return float(fcd_lib.get_fcd(gen, ref))
    except Exception as e:
        print(f"    FCD failed: {e}")
        return None


def load_smiles_from_file(path):
    """Load SELFIES from a text file and convert to canonical SMILES."""
    selfies_list = [s.strip() for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    smiles = [s for s in (selfies_to_smiles(sf) for sf in selfies_list) if s]
    return smiles


# ── JSON patching ─────────────────────────────────────────────────────────────

def patch_json(json_path, key_path, value):
    """
    Patch a nested key in a JSON file.
    key_path is a list of keys, e.g. ["best_checkpoint", 0, "metrics", "fcd"]
    """
    if not json_path.exists():
        return
    data = json.loads(json_path.read_text(encoding="utf-8"))
    node = data
    for k in key_path[:-1]:
        if isinstance(node, list):
            node = node[k]
        else:
            node = node.get(k, {})
    if isinstance(node, dict):
        node[key_path[-1]] = value
    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ── Discovery: find all sample files and their associated JSONs ───────────────

def discover_tasks(analysis_dir):
    """
    Walk analysis_dir and find all .txt sample files.
    Returns list of dicts: {samples_file, json_file (or None), json_key_path, label}
    """
    tasks = []
    analysis_dir = Path(analysis_dir)

    # ── analyze_checkpoints output ────────────────────────────────────────────
    for ckpt_dir in ["base/checkpoints_early", "base/checkpoints_full"]:
        d = analysis_dir / ckpt_dir
        if not d.exists():
            continue
        json_path = d / "checkpoint_evolution_full.json"
        for f in sorted(d.glob("samples_step*.txt")):
            step = int(f.stem.replace("samples_step", ""))
            tasks.append({
                "label":      f"checkpoints/{ckpt_dir.split('/')[-1]}/step{step}",
                "samples":    f,
                "json_file":  json_path,
                "patch_fn":   lambda data, v, s=step: _patch_ckpt_fcd(data, s, v),
            })

    # ── analyze_layers output ─────────────────────────────────────────────────
    for model_dir in ["base/layers", "finetuned/layers"]:
        d = analysis_dir / model_dir
        if not d.exists():
            continue
        json_path = d / "layer_analysis_full.json"
        for f in sorted(d.glob("samples_*_layer*.txt")):
            # filename: samples_best_checkpoint_layer0.txt
            parts = f.stem.split("_layer")
            model_tag = parts[0].replace("samples_", "")
            layer_k   = int(parts[1])
            json_key  = "best_checkpoint" if "best" in model_tag else "random_init"
            tasks.append({
                "label":   f"{model_dir}/{model_tag}/layer{layer_k}",
                "samples": f,
                "json_file": json_path,
                "patch_fn": lambda data, v, jk=json_key, k=layer_k: _patch_layer_fcd(data, jk, k, v),
            })

    # ── analyze_autoregressive output ─────────────────────────────────────────
    for model_dir in ["base/autoregressive", "finetuned/autoregressive"]:
        d = analysis_dir / model_dir
        if not d.exists():
            continue
        json_path = d / "layerwise_autoregressive_metric_evolution.json"
        for f in sorted(d.glob("autoregressive_layer_*.txt")):
            layer_k = int(f.stem.split("_layer_")[1])
            tasks.append({
                "label":   f"{model_dir}/layer{layer_k}",
                "samples": f,
                "json_file": json_path,
                "patch_fn": lambda data, v, k=layer_k: _patch_autoregressive_fcd(data, k, v),
            })

    # ── compare_models output ─────────────────────────────────────────────────
    comp_dir = analysis_dir / "comparison"
    if comp_dir.exists():
        json_path = comp_dir / "comparison.json"
        for tag in ["base", "finetuned"]:
            f = comp_dir / f"molecules_{tag}.txt"
            if f.exists():
                tasks.append({
                    "label":   f"comparison/{tag}",
                    "samples": f,
                    "json_file": json_path,
                    "patch_fn": lambda data, v, t=tag: data.__setitem__(t, {**data.get(t, {}), "fcd": v}) or data,
                })

    # ── sweep_sampling output ─────────────────────────────────────────────────
    for model_dir in ["base/sampling_sweep", "finetuned/sampling_sweep"]:
        d = analysis_dir / model_dir / "samples"
        if not d.exists():
            continue
        json_path = analysis_dir / model_dir / "sweep_results.json"
        for f in sorted(d.glob("samples_temp*_topp*.txt")):
            # filename: samples_temp1.0_topp0.9.txt
            stem  = f.stem.replace("samples_", "")      # temp1.0_topp0.9
            parts = stem.split("_topp")
            temp  = float(parts[0].replace("temp", ""))
            top_p = float(parts[1])
            json_key = f"temp={temp}_top_p={top_p}"
            tasks.append({
                "label":   f"{model_dir}/{stem}",
                "samples": f,
                "json_file": json_path,
                "patch_fn": lambda data, v, k=json_key: (
                    data.__setitem__(k, {**data.get(k, {}), "fcd": v}) or data
                ),
            })

    return tasks


# ── JSON patch helpers ────────────────────────────────────────────────────────

def _patch_ckpt_fcd(data, step, value):
    for entry in data:
        if entry.get("step") == step:
            entry.setdefault("metrics", {})["fcd"] = value
    return data


def _patch_layer_fcd(data, model_key, layer_k, value):
    for entry in data.get(model_key, []):
        if entry.get("n_layers") == layer_k:
            entry.setdefault("metrics", {})["fcd"] = value
    return data


def _patch_autoregressive_fcd(data, layer_k, value):
    for entry in data.get("layer_summary", []):
        if entry.get("layer") == layer_k:
            entry.setdefault("metrics", {})["fcd"] = value
    return data


def apply_patch(task, value):
    """Apply the patch function to the JSON file."""
    jf = task.get("json_file")
    if jf is None or not Path(jf).exists():
        return
    data = json.loads(Path(jf).read_text(encoding="utf-8"))
    result = task["patch_fn"](data, value)
    if result is not None:
        data = result
    Path(jf).write_text(json.dumps(data, indent=2), encoding="utf-8")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis_dir", default="runs/analysis_full")
    parser.add_argument("--data_dir",     default="data/processed")
    parser.add_argument("--n_ref",        type=int, default=10000,
                        help="Number of training SMILES to use as FCD reference")
    parser.add_argument("--seed",         type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    # Build reference SMILES from training data
    print("Loading training SMILES for FCD reference ...")
    train_path = Path(args.data_dir) / "train_selfies.txt"
    train_selfies = [s for s in train_path.read_text(encoding="utf-8").splitlines() if s.strip()]
    print(f"  Converting {min(args.n_ref * 2, len(train_selfies)):,} training SELFIES to SMILES ...")
    ref_smiles = []
    for s in train_selfies[:args.n_ref * 2]:
        smi = selfies_to_smiles(s)
        if smi:
            ref_smiles.append(smi)
        if len(ref_smiles) >= args.n_ref:
            break
    print(f"  Reference set: {len(ref_smiles):,} SMILES")

    # Discover all sample files
    tasks = discover_tasks(args.analysis_dir)
    print(f"\nFound {len(tasks)} sample files to evaluate FCD on\n")

    results = []
    for i, task in enumerate(tasks, 1):
        path = task["samples"]
        print(f"[{i:>2}/{len(tasks)}] {task['label']} ({path.name}) ...", end="  ", flush=True)

        gen_smiles = load_smiles_from_file(path)
        if len(gen_smiles) < 2:
            print("too few valid SMILES, skipping")
            results.append({"label": task["label"], "fcd": None, "n_gen": len(gen_smiles)})
            continue

        fcd_score = compute_fcd(gen_smiles, ref_smiles, args.n_ref)
        print(f"FCD = {fcd_score:.4f}" if fcd_score is not None else "failed")

        # Patch into corresponding JSON
        apply_patch(task, fcd_score)
        results.append({"label": task["label"], "fcd": fcd_score, "n_gen": len(gen_smiles)})

    # Save FCD-only summary
    out_path = Path(args.analysis_dir) / "fcd_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nAll FCD results saved -> {out_path}")

    # Print summary
    print(f"\n{'Label':<50} {'n_gen':>6}  {'FCD':>8}")
    print("-" * 68)
    for r in results:
        fcd_str = f"{r['fcd']:.4f}" if r["fcd"] is not None else "N/A"
        print(f"  {r['label']:<48} {r['n_gen']:>6}  {fcd_str:>8}")


if __name__ == "__main__":
    main()
