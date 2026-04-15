# LLM for De Novo Molecule Generation

A **decoder-only Transformer language model built from scratch** and trained to generate novel drug-like molecules. The model is trained on the ZINC database using the **SELFIES molecular representation** and evaluated with a comprehensive suite of cheminformatics metrics. A fine-tuning stage further biases generation toward high-quality, synthesisable drug candidates.

---

## Overview

| Component | Detail |
|---|---|
| Model | Decoder-only Transformer (GPT-style), built from scratch |
| Representation | SELFIES (Self-Referencing Embedded Strings) |
| Training data | ZINC — 199,565 molecules (80/10/10 split) |
| Fine-tuning data | 12,470 molecules with QED ≥ 0.84, SA ≤ 2.5, Lipinski pass |
| Parameters | 12.7 M |
| Task | Unconditional de novo molecule generation |

---

## How to Run

There are three scenarios depending on your starting point.

---

### Scenario A — Start completely from scratch

Follow these steps in order. Each step must complete before the next.

**Prerequisites:** conda installed, ~3 GB disk space, a machine with MPS (Apple Silicon) or CUDA GPU recommended (CPU will work but training will be very slow).

```bash
# 1. Clone and enter the repo
git clone <repo-url>
cd AI-CS-F407-LLM-for-Molecule-Generation

# 2. Create environment
conda create -n molgen python=3.10 -y
conda activate molgen
conda install -c conda-forge rdkit -y
pip install torch torchvision torchaudio          # macOS
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121  # CUDA

pip install selfies fcd scipy matplotlib numpy pyyaml pytest jupyter py3Dmol

# 3. Download ZINC (~249k molecules)
mkdir -p data/raw
curl -L https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv \
     -o data/raw/zinc_raw.csv
tail -n +2 data/raw/zinc_raw.csv | cut -d',' -f1 | tr -d '"' > data/raw/zinc_smiles.txt

# 4. Preprocess: SMILES → SELFIES, dedup, split 80/10/10
python src/preprocess.py \
  --input data/raw/zinc_smiles.txt \
  --output_dir data/processed \
  --max_len 120 \
  --max_samples 250000
# Output: data/processed/train_selfies.txt (199,565), val_selfies.txt, test_selfies.txt

# 5. Build vocabulary and encode sequences
python src/tokenizer.py --data_dir data/processed
# Output: data/processed/vocab.json (105 tokens), encoded_{train,val,test}.json

# 6. Verify the pipeline works (smoke test — ~30 seconds)
python src/train.py --config configs/smoke.yaml --run_name smoke

# 7. Train base model  (~8–12 hours on Apple MPS, ~3–4 h on a single GPU)
export KMP_DUPLICATE_LIB_OK=TRUE   # macOS only
python src/train.py \
  --config configs/small.yaml \
  --run_name zinc_selfies_4x512
# Best checkpoint saved to: runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt
# Resume if interrupted: add --resume runs/zinc_selfies_4x512/checkpoints/ckpt.pt

# 8. Filter drug-like subset for fine-tuning
python src/filter_druglike.py \
  --input_dir data/processed \
  --output_dir data/processed_druglike \
  --min_qed 0.84 \
  --max_sa 2.5
# Keeps ~12,470 molecules (QED≥0.84, SA≤2.5, Lipinski pass)

# 9. Encode drug-like splits using the EXISTING vocabulary (do not rebuild)
python3 -c "
import json, selfies as sf
from pathlib import Path
vocab = json.loads(Path('data/processed/vocab.json').read_text())
tok2id = {t: i for i, t in enumerate(vocab)}
for split in ['train', 'val', 'test']:
    lines = Path(f'data/processed_druglike/{split}_selfies.txt').read_text().splitlines()
    encoded = []
    for s in lines:
        ids = [tok2id.get(t, tok2id['<UNK>'])
               for t in ['<BOS>'] + list(sf.split_selfies(s)) + ['<EOS>']]
        encoded.append(ids)
    Path(f'data/processed_druglike/encoded_{split}.json').write_text(json.dumps(encoded))
print('Done')
"

# 10. Fine-tune on drug-like subset (~28 minutes on Apple MPS)
python src/train.py \
  --config configs/finetune.yaml \
  --run_name zinc_selfies_4x512_druglike \
  --resume runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt
# Best checkpoint saved to: runs/zinc_selfies_4x512_druglike/checkpoints/ckpt_best.pt

# 11. Run full analysis suite
KMP_DUPLICATE_LIB_OK=TRUE python src/run_all_analysis.py \
  --skip_fcd \
  --out_dir runs/analysis_full \
  --num_samples 500
# Wall time: ~3.5–4 hours. Outputs in runs/analysis_full/

# 12. Compute FCD post-hoc (~5–10 minutes)
KMP_DUPLICATE_LIB_OK=TRUE python src/compute_fcd_posthoc.py \
  --analysis_dir runs/analysis_full

# 13. Compute extra metrics: TPSA, Veber, NN Tanimoto, correlation plots (~10 minutes)
KMP_DUPLICATE_LIB_OK=TRUE python src/compute_posthoc_extras.py \
  --analysis_dir runs/analysis_full

# 14. Regenerate all plots with FCD now filled in
python src/regenerate_plots.py --analysis_dir runs/analysis_full
```

---

### Scenario B — Checkpoints already trained, run analysis only

Skip steps 1–10 above. Use the master pipeline to run everything automatically:

```bash
export KMP_DUPLICATE_LIB_OK=TRUE   # macOS only

# Run all 11 analyses (crash-safe: done tasks are automatically skipped on re-run)
python src/run_all_analysis.py \
  --skip_fcd \
  --out_dir  runs/analysis_full \
  --num_samples 500

# Post-hoc FCD, extra metrics, and plot regeneration
python src/compute_fcd_posthoc.py   --analysis_dir runs/analysis_full
python src/compute_posthoc_extras.py --analysis_dir runs/analysis_full
python src/regenerate_plots.py      --analysis_dir runs/analysis_full
```

Re-run only specific failed tasks with `--only` (task names match the Tag column in the pipeline summary):

```bash
python src/run_all_analysis.py --skip_fcd --only sweep_base sweep_finetuned
python src/run_all_analysis.py --skip_fcd --only compare
```

Force re-run a completed task (ignore its done-file):

```bash
python src/run_all_analysis.py --skip_fcd --only layers_base --force
```

---

### Scenario B2 — Run individual analysis scripts directly

Each script can also be run standalone. Use this when you want to tweak a single analysis without triggering the full pipeline.

#### Checkpoint evolution (how metrics change across training)

```bash
# Early training: init → 10k in steps of 2000
python src/analyze_checkpoints.py \
  --run_dir   runs/zinc_selfies_4x512 \
  --every     2000 \
  --max_step  10000 \
  --out_dir   runs/analysis_full/base/checkpoints_early \
  --data_dir  data/processed \
  --num_samples 500 \
  --skip_fcd

# Full training: init → best in steps of 10k
python src/analyze_checkpoints.py \
  --run_dir   runs/zinc_selfies_4x512 \
  --every     10000 \
  --out_dir   runs/analysis_full/base/checkpoints_full \
  --data_dir  data/processed \
  --num_samples 500 \
  --skip_fcd
```

**Outputs:** `checkpoint_evolution.png`, `checkpoint_property_distributions.png`, `checkpoint_evolution_full.json`

---

#### Per-layer depth analysis (best checkpoint + random init)

```bash
# Base model
python src/analyze_layers.py \
  --checkpoint runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
  --out_dir    runs/analysis_full/base/layers \
  --data_dir   data/processed \
  --num_samples 500 \
  --skip_fcd

# Fine-tuned model
python src/analyze_layers.py \
  --checkpoint runs/zinc_selfies_4x512_druglike/checkpoints/ckpt_best.pt \
  --out_dir    runs/analysis_full/finetuned/layers \
  --data_dir   data/processed \
  --num_samples 500 \
  --skip_fcd
```

**Outputs:** `layer_evolution_best_checkpoint.png`, `layer_evolution_random_init.png`, `layer_comparison.png`, `layer_entropy_comparison.png`, `layer_analysis_full.json`

---

#### Layer-wise autoregressive + prediction entropy heatmap

```bash
# Base model
python src/analyze_autoregressive.py \
  --checkpoint runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
  --out_dir    runs/analysis_full/base/autoregressive \
  --data_dir   data/processed \
  --num_samples 500 \
  --skip_fcd

# Fine-tuned model
python src/analyze_autoregressive.py \
  --checkpoint runs/zinc_selfies_4x512_druglike/checkpoints/ckpt_best.pt \
  --out_dir    runs/analysis_full/finetuned/autoregressive \
  --data_dir   data/processed \
  --num_samples 500 \
  --skip_fcd
```

**Outputs:** `layerwise_autoregressive_metric_evolution.png`, `layer_step_entropy_heatmap.png`, `layer_step_entropy_curves.png`

> Note: this script runs two full generation passes (quality metrics + entropy tracking), so it takes ~40 min per model at 500 samples.

---

#### Attention head classification and visualisation

```bash
# Base model
python src/analyze_attention.py \
  --checkpoint   runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
  --out_dir      runs/analysis_full/base/attention \
  --data_dir     data/processed \
  --num_molecules 10

# Fine-tuned model
python src/analyze_attention.py \
  --checkpoint   runs/zinc_selfies_4x512_druglike/checkpoints/ckpt_best.pt \
  --out_dir      runs/analysis_full/finetuned/attention \
  --data_dir     data/processed \
  --num_molecules 10
```

**Outputs:** `attention_head_types.png`, `attention_viz_*.png`, `attention_analysis.json`

---

#### Temperature × top-p sampling sweep

```bash
# Base model (30 combinations × 500 samples ≈ 2 hours)
python src/sweep_sampling.py \
  --checkpoint  runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
  --out_dir     runs/analysis_full/base/sampling_sweep \
  --data_dir    data/processed \
  --num_samples 500

# Fine-tuned model
python src/sweep_sampling.py \
  --checkpoint  runs/zinc_selfies_4x512_druglike/checkpoints/ckpt_best.pt \
  --out_dir     runs/analysis_full/finetuned/sampling_sweep \
  --data_dir    data/processed \
  --num_samples 500

# Custom grid (faster)
python src/sweep_sampling.py \
  --checkpoint    runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
  --temperatures  0.8 1.0 1.2 \
  --top_ps        0.9 1.0 \
  --num_samples   200
```

**Outputs:** `heatmap_<metric>.png` (one per metric), `line_temperature.png`, `line_top_p.png`, `sweep_summary.txt`, `sweep_results.json`, `samples/` (one .txt per combination)

---

#### Base vs fine-tuned comparison

```bash
python src/compare_models.py \
  --base      runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
  --finetuned runs/zinc_selfies_4x512_druglike/checkpoints/ckpt_best.pt \
  --out_dir   runs/analysis_full/comparison \
  --data_dir  data/processed \
  --num_samples 500
```

**Outputs:** `distributions.png`, `metrics_bar.png`, `mol_grid_base.svg`, `mol_grid_finetuned.svg`, `loss_curve.png`, `comparison.json`

---

#### Post-hoc metrics (run after all analyses complete)

```bash
# FCD — patches fcd into every checkpoint/layer/sweep JSON
python src/compute_fcd_posthoc.py \
  --analysis_dir runs/analysis_full \
  --data_dir     data/processed \
  --n_ref        10000

# Extra metrics — TPSA, Veber, NN Tanimoto, correlation/context-length plots
python src/compute_posthoc_extras.py \
  --analysis_dir runs/analysis_full \
  --data_dir     data/processed
# Add --skip_nn to skip NN Tanimoto (~30s saving)

# Regenerate all plots after FCD and extras are patched in
python src/regenerate_plots.py --analysis_dir runs/analysis_full
```

---

### Scenario C — Quick generation and evaluation only

Just want to generate molecules and see metrics without running the full analysis suite:

```bash
export KMP_DUPLICATE_LIB_OK=TRUE

# Generate 1000 molecules from the base model
python src/sample.py \
  --checkpoint runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
  --num_samples 1000 \
  --temperature 1.0 \
  --top_p 0.9 \
  --out_file runs/zinc_selfies_4x512/samples.txt

# Evaluate
python src/evaluate.py \
  --samples   runs/zinc_selfies_4x512/samples.txt \
  --train_data data/processed/train_selfies.txt

# Plot loss curves and property distributions
python src/plot_eval.py --run_dir runs/zinc_selfies_4x512

# Generate from fine-tuned model
python src/sample.py \
  --checkpoint runs/zinc_selfies_4x512_druglike/checkpoints/ckpt_best.pt \
  --num_samples 1000 \
  --out_file runs/zinc_selfies_4x512_druglike/samples.txt

# Side-by-side comparison of both models
python src/compare_models.py \
  --base      runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
  --finetuned runs/zinc_selfies_4x512_druglike/checkpoints/ckpt_best.pt \
  --out_dir   runs/comparison \
  --num_samples 500
```

---

### Expected Runtimes (Apple MPS / M-series Mac)

| Step | Time |
|---|---|
| Preprocess + tokenize | ~5 min |
| Base model training (47k steps) | ~8–12 hours |
| Fine-tuning (5k steps) | ~28 min |
| Full analysis pipeline (11 tasks, 500 samples each) | ~3.5–4 hours |
| Sampling sweep (30 combos × 500 samples) | ~2–2.5 hours per model |
| FCD post-hoc (all files) | ~5–10 min |
| Extra metrics post-hoc | ~10–15 min |

On a CUDA GPU (e.g. RTX 3090) training is ~3–4× faster.

---

## Core Idea

Molecules are represented as SELFIES strings — a robust string encoding that **guarantees 100% syntactic validity** (every string decodes to a valid molecule). The model learns to autoregressively complete molecules token by token:

$$P(\text{molecule}) = \prod_{t=1}^{T} P(x_t \mid x_{<t})$$

New molecules are sampled from this learned distribution using top-p (nucleus) sampling.

---

## Results

### Base Model (trained 47,300 steps on full ZINC)

| Metric | Value |
|---|---|
| Validity | 100% |
| Uniqueness | 100% |
| Novelty | 100% |
| Mean QED | 0.751 |
| Mean SA Score | 2.82 |
| Mean MW | 340 Da |
| Mean logP | 2.70 |
| Lipinski pass | 98.0% |
| QED ≥ 0.84 | 27.6% |
| SA ≤ 2.5 | 39.8% |
| Veber pass (TPSA ≤ 140, RotBonds ≤ 10) | 99.6% |
| Tanimoto diversity | ~0.87 |

### Fine-tuned Model (5,000 steps from base; best checkpoint at step 1,300)

| Metric | Base | Fine-tuned | Change |
|---|---|---|---|
| Validity | 100% | 100% | — |
| Mean QED | 0.751 | **0.857** | +14% |
| Mean SA Score | 2.82 | **2.09** | −26% |
| QED ≥ 0.84 | 27.6% | **68.6%** | +148% |
| SA ≤ 2.5 | 39.8% | **89.6%** | +125% |
| Lipinski pass | 98.0% | **99.4%** | +1.4 pp |
| Veber pass | 99.6% | **100%** | +0.4 pp |
| Mean MW | 340 Da | 321 Da | lighter |

Fine-tuning substantially shifts the generated distribution toward drug-like, synthesisable molecules while maintaining 100% validity.

---

## Repository Structure

```
.
├── configs/
│   ├── base.yaml           # 8L × 512d — large run (not used in primary experiments)
│   ├── small.yaml          # 4L × 512d — primary base model config
│   ├── finetune.yaml       # 4L × 512d fine-tune on drug-like subset
│   └── smoke.yaml          # 2L × 64d — pipeline verification (~30 s)
│
├── src/
│   ├── model/
│   │   ├── attention.py            # Multi-head causal self-attention (from scratch)
│   │   ├── block.py                # Pre-norm Transformer block (Attention + FFN)
│   │   └── transformer_lm.py      # Full decoder-only LM, weight-tied embeddings
│   │
│   ├── preprocess.py               # SMILES → SELFIES, dedup, train/val/test split
│   ├── tokenizer.py                # SELFIES vocab construction + sequence encoding
│   ├── dataset.py                  # PyTorch Dataset for encoded token sequences
│   ├── train.py                    # Training loop with warmup LR, grad clip, checkpointing
│   ├── sample.py                   # Autoregressive generation with temperature + top-p
│   ├── evaluate.py                 # Validity / novelty / diversity / FCD metrics
│   ├── filter_druglike.py          # Filter ZINC by QED/SA/Lipinski for fine-tuning data
│   │
│   ├── analyze_checkpoints.py      # Metric evolution across training checkpoints
│   ├── analyze_layers.py           # Per-layer quality metrics + logit-lens analysis
│   ├── analyze_autoregressive.py   # Layer-wise autoregressive generation + entropy heatmap
│   ├── analyze_attention.py        # Attention head classification + visualisation
│   ├── compare_models.py           # Side-by-side base vs fine-tuned comparison
│   ├── sweep_sampling.py           # Temperature × top-p hyperparameter grid sweep
│   │
│   ├── run_all_analysis.py         # Master pipeline: runs all 11 analyses back-to-back
│   ├── compute_fcd_posthoc.py      # Post-hoc FCD computation on all saved samples
│   ├── compute_posthoc_extras.py   # Post-hoc TPSA, Veber, NN Tanimoto, correlations
│   ├── regenerate_plots.py         # Re-render all plots from JSON (after FCD patch)
│   │
│   ├── plot_eval.py                # Loss curves + property distribution plots
│   ├── visualize_attention.py      # Per-head attention heatmaps
│   ├── visualize_layer_probs.py    # Logit-lens token probability across layers
│   ├── visualize_data.py           # Browse & render dataset molecules
│   ├── visualize_samples.py        # 2D molecule grids from generated samples
│   └── utils.py                    # Shared helpers (vocab loading, etc.)
│
├── explore_data.ipynb              # Interactive dataset explorer (2D/3D, properties)
├── demo.ipynb                      # End-to-end demo: generate → evaluate → visualise
│
├── tokenizer/                      # Standalone SMILES BPE tokenizer
├── tests/                          # pytest test suite
│
├── data/
│   ├── raw/                        # Raw ZINC SMILES (not tracked)
│   ├── processed/                  # SELFIES splits + vocab + encoded sequences
│   └── processed_druglike/         # Drug-like subset (QED ≥ 0.84, SA ≤ 2.5)
│
└── runs/
    ├── zinc_selfies_4x512/         # Base model run (4L × 512d, 47k steps)
    │   ├── run_info.json
    │   ├── train_log.jsonl
    │   ├── val_log.jsonl
    │   └── checkpoints/
    │       ├── ckpt_best.pt        # Step 45,000 — val loss 0.6066
    │       └── ckpt_NNNNN.pt       # Periodic checkpoints every 2,000 steps
    │
    ├── zinc_selfies_4x512_druglike/ # Fine-tuned model (from base, 5k steps)
    │   └── checkpoints/
    │       └── ckpt_best.pt        # Step 1,300 — val loss 0.5153
    │
    └── analysis_full/              # All analysis outputs
        ├── base/
        │   ├── checkpoints_early/  # Steps 0, 2k, 4k, 6k, 8k, 10k
        │   ├── checkpoints_full/   # Steps 0, 10k, 20k, 30k, 40k, 46k, best
        │   ├── layers/             # Per-layer quality (best ckpt + random init)
        │   ├── autoregressive/     # Layer-wise generation + entropy heatmap
        │   ├── attention/          # Head classifications + visualisations
        │   └── sampling_sweep/     # 6 temps × 5 top-p values = 30 combos
        ├── finetuned/              # Same analyses for fine-tuned model
        ├── comparison/             # Base vs fine-tuned side-by-side
        ├── extras/                 # Post-hoc extra plots (TPSA, correlations, etc.)
        ├── logs/                   # Per-task stdout logs
        ├── fcd_results.json        # FCD scores for all sample files
        ├── extras_results.json     # TPSA, Veber, NN Tanimoto for all sample files
        └── run_log.jsonl           # Pipeline run history (crash-safe)
```

---

## Model Architecture

### Transformer LM

```
Input IDs (B, T)
    ↓
Token Embedding (vocab_size → d_model)  ← weight-tied with output head
    + Positional Embedding (learned, max T positions)
    ↓  Dropout
[TransformerBlock × n_layers]
    ├── LayerNorm (pre-norm)
    ├── Multi-head causal self-attention
    │       ├── Q, K, V projections (d_model → d_model)
    │       ├── Scaled dot-product attention + causal mask
    │       └── Output projection
    ├── Residual connection
    ├── LayerNorm (pre-norm)
    ├── FFN: Linear(d_model → ffn_dim) → GELU → Linear(ffn_dim → d_model)
    └── Residual connection
    ↓
Final LayerNorm
    ↓
LM Head (d_model → vocab_size)  ← shares weights with Token Embedding
```

**Weight tying:** the input token embedding matrix and the output projection share weights (`lm_head.weight = token_emb.weight`). This reduces parameters and improves generalisation.

### Hyperparameters (primary run: `small.yaml`)

| Parameter | Value |
|---|---|
| Layers | 4 |
| d_model | 512 |
| Attention heads | 8 |
| FFN dimension | 2,048 |
| Context length | 128 tokens |
| Dropout | 0.10 (base) / 0.15 (fine-tune) |
| Positional encoding | Learned |
| Total parameters | **12.7 M** |

### Training Details

| Setting | Base | Fine-tune |
|---|---|---|
| Dataset | 199,565 ZINC molecules | 12,470 drug-like molecules |
| Steps | 47,300 | 5,000 (best at 1,300) |
| Batch size | 128 | 64 |
| Learning rate | 3 × 10⁻⁴ | 3 × 10⁻⁵ |
| Warmup steps | 1,000 | 50 |
| Weight decay | 0.01 | 0.05 |
| Gradient clip | 1.0 | 1.0 |
| Best val loss | 0.6066 (PPL 1.834) | 0.5153 |
| Device | Apple MPS | Apple MPS |

---

## Installation

### Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.0
- RDKit (conda)
- selfies, fcd, numpy, matplotlib, scipy, pyyaml

### macOS (Apple Silicon / Intel)

```bash
conda create -n molgen python=3.10
conda activate molgen
conda install -c conda-forge rdkit
pip install torch torchvision torchaudio
pip install selfies fcd scipy matplotlib numpy pyyaml pytest pytest-cov jupyter py3Dmol
```

### Linux / Windows (CUDA)

```bash
conda create -n molgen python=3.10
conda activate molgen
conda install -c conda-forge rdkit
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install selfies fcd scipy matplotlib numpy pyyaml pytest pytest-cov jupyter py3Dmol
```

> **macOS note:** If you hit `OMP: Error #15` (OpenMP conflict), prefix commands with:
> ```bash
> export KMP_DUPLICATE_LIB_OK=TRUE
> ```

---

## Training Pipeline

### Step 1 — Download ZINC

```bash
curl -L https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv \
     -o data/raw/zinc_raw.csv
tail -n +2 data/raw/zinc_raw.csv | cut -d',' -f1 | tr -d '"' > data/raw/zinc_smiles.txt
wc -l data/raw/zinc_smiles.txt   # expect ~249,000
```

### Step 2 — Preprocess

Sanitize SMILES with RDKit, convert to SELFIES, deduplicate, 80/10/10 split.

```bash
python src/preprocess.py \
  --input data/raw/zinc_smiles.txt \
  --output_dir data/processed \
  --max_len 120 \
  --max_samples 250000
```

Outputs: `data/processed/{train,val,test}_selfies.txt`

### Step 3 — Build Vocabulary & Encode

```bash
python src/tokenizer.py --data_dir data/processed
```

Outputs: `data/processed/vocab.json` (105 tokens), `encoded_{train,val,test}.json`

> **Important for fine-tuning:** always encode with the existing `vocab.json` — never rebuild it. Rebuilding would reassign token IDs and corrupt the pre-trained embeddings.

### Step 4 — Train Base Model

```bash
python src/train.py \
  --config configs/small.yaml \
  --run_name zinc_selfies_4x512
```

Resume after interruption:

```bash
python src/train.py \
  --config configs/small.yaml \
  --run_name zinc_selfies_4x512 \
  --resume runs/zinc_selfies_4x512/checkpoints/ckpt.pt
```

Smoke test (verifies the full pipeline in ~30 s):

```bash
python src/train.py --config configs/smoke.yaml --run_name smoke
```

### Step 5 — Generate Molecules

```bash
python src/sample.py \
  --checkpoint runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
  --num_samples 1000 \
  --temperature 1.0 \
  --top_p 0.9 \
  --out_file runs/zinc_selfies_4x512/samples.txt
```

### Step 6 — Evaluate

```bash
python src/evaluate.py \
  --samples runs/zinc_selfies_4x512/samples.txt \
  --train_data data/processed/train_selfies.txt
```

| Metric | Description |
|---|---|
| Validity | % strings that decode to valid molecules (always 100% with SELFIES) |
| Uniqueness | % unique molecules in the generated set |
| Novelty | % not seen in the training set |
| QED | Quantitative Estimate of Drug-likeness (0–1, higher is better) |
| SA Score | Synthetic Accessibility Score (1–10, lower is easier) |
| MW / logP | Molecular weight and lipophilicity distributions |
| Lipinski pass | MW < 500, logP ≤ 5, HBD ≤ 5, HBA ≤ 10 |
| Tanimoto diversity | Mean pairwise structural diversity (Morgan fingerprints) |
| Scaffold novelty | Fraction of novel Murcko scaffolds vs training set |
| FCD | Fréchet ChemNet Distance — lower = closer to training distribution |

---

## Fine-tuning for Drug-likeness

Fine-tuning adapts the base model to generate higher-quality drug candidates by continuing training on a filtered subset.

### Step 1 — Filter Drug-like Subset

```bash
python src/filter_druglike.py \
  --input_dir data/processed \
  --output_dir data/processed_druglike \
  --min_qed 0.84 \
  --max_sa 2.5
```

This filters for molecules with QED ≥ 0.84 AND SA ≤ 2.5 AND Lipinski pass, keeping **12,470 molecules** (6.2% of ZINC). The existing `vocab.json` is copied unchanged to preserve embedding IDs.

Encode the filtered dataset with the original vocabulary:

```bash
python3 -c "
import json, selfies as sf
from pathlib import Path

vocab = json.loads(Path('data/processed/vocab.json').read_text())
tok2id = {t: i for i, t in enumerate(vocab)}

for split in ['train', 'val', 'test']:
    selfies_lines = Path(f'data/processed_druglike/{split}_selfies.txt').read_text().splitlines()
    encoded = []
    for s in selfies_lines:
        ids = [tok2id.get(t, tok2id['<UNK>']) for t in ['<BOS>'] + list(sf.split_selfies(s)) + ['<EOS>']]
        encoded.append(ids)
    Path(f'data/processed_druglike/encoded_{split}.json').write_text(json.dumps(encoded))
"
```

### Step 2 — Fine-tune

```bash
python src/train.py \
  --config configs/finetune.yaml \
  --run_name zinc_selfies_4x512_druglike \
  --resume runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt
```

Key differences from base training: 10× lower learning rate (3 × 10⁻⁵), stronger regularisation (dropout 0.15, weight decay 0.05), frequent evaluation every 100 steps to catch the best checkpoint early.

---

## Analysis Suite

A full suite of post-hoc analyses is available. Run all of them sequentially with the master pipeline:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python src/run_all_analysis.py --skip_fcd
```

### Individual Scripts

#### `analyze_checkpoints.py` — Training Progression

Evaluates the model at multiple checkpoints and plots metric evolution across training.

```bash
# Early training: init, 2k, 4k, 6k, 8k, 10k steps
python src/analyze_checkpoints.py \
  --run_dir runs/zinc_selfies_4x512 \
  --every 2000 --max_step 10000 \
  --out_dir runs/analysis_full/base/checkpoints_early \
  --num_samples 500 --skip_fcd

# Full training: init, 10k, 20k, 30k, 40k, 46k, best
python src/analyze_checkpoints.py \
  --run_dir runs/zinc_selfies_4x512 \
  --every 10000 \
  --out_dir runs/analysis_full/base/checkpoints_full \
  --num_samples 500 --skip_fcd
```

**Outputs:** `checkpoint_evolution.png`, `checkpoint_property_distributions.png`, `checkpoint_evolution_full.json`

---

#### `analyze_layers.py` — Per-Layer Depth Analysis

Generates molecules using only the first *k* layers (k = 0 … 4) and measures quality at each depth. Also runs logit-lens: a single forward pass through the full model to extract per-layer token probability distributions and Shannon entropy.

```bash
python src/analyze_layers.py \
  --checkpoint runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
  --out_dir runs/analysis_full/base/layers \
  --num_samples 500 --skip_fcd
```

**Outputs:** `layer_evolution_best_checkpoint.png`, `layer_evolution_random_init.png`, `layer_comparison.png`, `layer_entropy_comparison.png`, `layer_prob_distributions_*.png`, `layer_analysis_full.json`

---

#### `analyze_autoregressive.py` — Layer-wise Entropy

**Part 1:** Autoregressively generates molecules with each layer count and evaluates quality metrics.

**Part 2:** Tracks Shannon entropy of the next-token prediction distribution at every generation step and every layer depth — showing *when* and *at what depth* the model becomes confident about molecular structure.

```bash
python src/analyze_autoregressive.py \
  --checkpoint runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
  --out_dir runs/analysis_full/base/autoregressive \
  --num_samples 500 --skip_fcd
```

**Outputs:** `layerwise_autoregressive_metric_evolution.png`, `layer_step_entropy_heatmap.png` (RdYlGn_r colourmap: red = uncertain, green = confident), `layer_step_entropy_curves.png`

---

#### `analyze_attention.py` — Attention Head Analysis

Classifies each attention head by its specialisation pattern and visualises attention weights for the most structurally complex molecule in the sample.

**Head types detected:** BOS-sink, local (attends to nearby tokens), diagonal (copies from previous position), structure (bimodal — jumps between key structural tokens), positional, global (diffuse).

```bash
python src/analyze_attention.py \
  --checkpoint runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
  --out_dir runs/analysis_full/base/attention \
  --num_molecules 10
```

**Outputs:** `attention_head_types.png`, `attention_viz_*.png`, `attention_analysis.json`

---

#### `sweep_sampling.py` — Hyperparameter Sweep

Varies temperature (0.7–1.2) and top-p (0.7–1.0) independently and measures how generation quality changes across the 30-combination grid.

```bash
python src/sweep_sampling.py \
  --checkpoint runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
  --out_dir runs/analysis_full/base/sampling_sweep \
  --num_samples 500
```

**Outputs:** `heatmap_<metric>.png` per metric, `line_temperature.png`, `line_top_p.png`, `sweep_summary.txt`, `sweep_results.json`, `samples/samples_temp*_topp*.txt`

---

#### `compare_models.py` — Base vs Fine-tuned

Generates 500 molecules from each model and produces overlaid property distributions, a normalised metric bar chart, 2D molecule grids, and the fine-tuning loss curve.

```bash
python src/compare_models.py \
  --base      runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
  --finetuned runs/zinc_selfies_4x512_druglike/checkpoints/ckpt_best.pt \
  --out_dir   runs/analysis_full/comparison \
  --num_samples 500
```

**Outputs:** `distributions.png`, `metrics_bar.png`, `mol_grid_base.svg`, `mol_grid_finetuned.svg`, `loss_curve.png`, `comparison.json`

---

### Master Pipeline

Runs all 11 tasks back-to-back with crash recovery (done-file skip logic):

```bash
KMP_DUPLICATE_LIB_OK=TRUE python src/run_all_analysis.py \
  --skip_fcd \
  --out_dir runs/analysis_full \
  --num_samples 500
```

| # | Task | Analysis | Checkpoints |
|---|---|---|---|
| 1 | checkpoints_early_base | analyze_checkpoints | init, 2k, 4k, 6k, 8k, 10k |
| 2 | checkpoints_full_base | analyze_checkpoints | init, 10k, 20k, 30k, 40k, 46k, best |
| 3 | layers_base | analyze_layers | best ckpt + random init |
| 4 | autoregressive_base | analyze_autoregressive | best ckpt |
| 5 | attention_base | analyze_attention | best ckpt |
| 6 | sweep_base | sweep_sampling | best ckpt |
| 7 | layers_finetuned | analyze_layers | finetuned best ckpt + random init |
| 8 | autoregressive_finetuned | analyze_autoregressive | finetuned best ckpt |
| 9 | attention_finetuned | analyze_attention | finetuned best ckpt |
| 10 | sweep_finetuned | sweep_sampling | finetuned best ckpt |
| 11 | compare | compare_models | base vs finetuned |

Re-run only specific tasks (e.g. after a crash):

```bash
KMP_DUPLICATE_LIB_OK=TRUE python src/run_all_analysis.py --skip_fcd --only sweep_base sweep_finetuned
```

---

### Post-hoc Metric Computation

FCD and additional metrics are computed after generation to avoid slowing down the main pipeline.

#### FCD (Fréchet ChemNet Distance)

Patches FCD into all saved JSON files:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python src/compute_fcd_posthoc.py \
  --analysis_dir runs/analysis_full \
  --n_ref 10000
```

#### Extra Metrics

Computes TPSA, Veber pass rate, ring count, aromatic fraction, and nearest-neighbour Tanimoto similarity to the training set for every saved sample file. Also generates supplementary correlation and cross-model similarity plots.

```bash
KMP_DUPLICATE_LIB_OK=TRUE python src/compute_posthoc_extras.py \
  --analysis_dir runs/analysis_full
```

New scalars patched into all JSONs: `mean_tpsa`, `mean_rotbonds`, `veber_pass_rate`, `mean_ring_count`, `mean_aromatic_frac`, `mean_nn_tanimoto`.

Extra plots saved to `runs/analysis_full/extras/`:

| Plot | What it shows |
|---|---|
| `context_length_quality_*.png` | Token length vs QED/SA (binned), one curve per checkpoint/layer |
| `property_correlation_base/finetuned.png` | Pearson correlation matrix: QED, SA, MW, logP, TPSA, RotBonds, Rings, token length |
| `qed_sa_scatter.png` | Drug-likeness vs synthetic accessibility scatter, base vs fine-tuned |
| `tpsa_distribution.png` | TPSA histogram with Veber 140 Å² limit marked |
| `nn_tanimoto_*.png` | Mean NN Tanimoto to training across checkpoints / layers |
| `cross_tanimoto.png` | Distribution of inter-set similarities between base and fine-tuned generated sets |
| `sweep_extra_heatmaps_*.png` | TPSA, Veber pass, ring count as temperature × top-p heatmaps |

#### Regenerate All Plots (after FCD is patched in)

```bash
python src/regenerate_plots.py --analysis_dir runs/analysis_full
```

Rerenders every metric plot from JSON — no model loading or generation needed.

---

### Full Post-generation Workflow

```bash
# 1. Run all analyses (skipping slow FCD)
KMP_DUPLICATE_LIB_OK=TRUE python src/run_all_analysis.py --skip_fcd

# 2. Compute FCD post-hoc on all saved samples
KMP_DUPLICATE_LIB_OK=TRUE python src/compute_fcd_posthoc.py

# 3. Compute extra metrics (TPSA, Veber, NN Tanimoto, cross-Tanimoto)
KMP_DUPLICATE_LIB_OK=TRUE python src/compute_posthoc_extras.py

# 4. Regenerate all plots with FCD filled in
python src/regenerate_plots.py
```

---

## Quick-start: Reproduce Everything

```bash
# Environment
conda create -n molgen python=3.10 && conda activate molgen
conda install -c conda-forge rdkit
pip install torch selfies fcd scipy matplotlib numpy pyyaml

# Data
curl -L <zinc_url> -o data/raw/zinc_raw.csv
tail -n +2 data/raw/zinc_raw.csv | cut -d',' -f1 | tr -d '"' > data/raw/zinc_smiles.txt
python src/preprocess.py --input data/raw/zinc_smiles.txt --output_dir data/processed
python src/tokenizer.py --data_dir data/processed

# Train base model
python src/train.py --config configs/small.yaml --run_name zinc_selfies_4x512

# Filter drug-like subset and fine-tune
python src/filter_druglike.py --input_dir data/processed --output_dir data/processed_druglike --min_qed 0.84 --max_sa 2.5
# [encode drug-like splits — see Fine-tuning section above]
python src/train.py --config configs/finetune.yaml --run_name zinc_selfies_4x512_druglike \
  --resume runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt

# Full analysis
KMP_DUPLICATE_LIB_OK=TRUE python src/run_all_analysis.py --skip_fcd
KMP_DUPLICATE_LIB_OK=TRUE python src/compute_fcd_posthoc.py
KMP_DUPLICATE_LIB_OK=TRUE python src/compute_posthoc_extras.py
python src/regenerate_plots.py
```

---

## Running Tests

```bash
pytest -v
```

Tests for `preprocess.py` and `evaluate.py` require RDKit and are automatically skipped if it is not installed.

---

## Common Issues

| Problem | Fix |
|---|---|
| `OMP: Error #15` (OpenMP conflict, macOS) | `export KMP_DUPLICATE_LIB_OK=TRUE` |
| `No module named 'rdkit'` | `conda install -c conda-forge rdkit` |
| `FileNotFoundError: encoded_train.json` during fine-tuning | Encode the drug-like splits manually using the existing `vocab.json` (see Fine-tuning Step 1) |
| `pin_memory` warning on MPS | Harmless — ignored automatically |
| Matplotlib `FixedLocator` error in checkpoint plots | Fixed — was caused by FCD=None for all steps making `valid_steps=[]` |
| FCD much worse after fine-tuning | Expected — FCD measures distance from full ZINC distribution; fine-tuned model deliberately moves away from it |
| CUDA version mismatch | Install PyTorch matching your driver: `pip install torch --index-url https://download.pytorch.org/whl/cu121` |

---

## Key Design Choices

**SELFIES over SMILES:** SELFIES guarantees 100% syntactic validity regardless of what the model generates — even at early training stages. SMILES would produce a meaningful validity score degrading from ~60% (random) to ~95%+ (trained), but would complicate evaluation and waste compute on invalid strings.

**Weight tying:** Sharing the token embedding and output projection matrices reduces parameters and creates a more semantically coherent embedding space — tokens that are similar in input context become similar in output probability.

**Post-hoc FCD:** Computing FCD requires loading a separate ChemNet model (~30 s per checkpoint). Skipping it during generation (30 checkpoints × 30 s = 15 min saved) and computing it once post-hoc with `compute_fcd_posthoc.py` is significantly more efficient.

**Vocabulary reuse for fine-tuning:** The fine-tuned model must use the exact same `vocab.json` as the base model. Rebuilding the vocabulary from the smaller drug-like dataset would reassign token integer IDs, making the pre-trained embeddings meaningless.

**Causal entropy normalisation:** Entropy per attention head is normalised by the *causal* maximum entropy at each position `i` (= log(i+1)), not `log(T)`. Using `log(T)` overestimates maximum entropy for early positions, causing nearly all heads to appear as "global" (diffuse attention).

---

## Summary

This project demonstrates that a **12.7 M parameter Transformer trained on molecular SELFIES strings** can learn chemical space and generate **100% valid, highly novel, drug-like molecules**. Fine-tuning on a small curated subset (12,470 molecules) shifts generation toward synthesisable drug candidates: QED ≥ 0.84 rate increases from **27.6% → 68.6%** and SA ≤ 2.5 rate from **39.8% → 89.6%**, with the model maintaining 100% validity and full Lipinski/Veber compliance throughout.
