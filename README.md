# Novel Molecule Generation with a Decoder-only Transformer

> Course project for [CS F407 — Artificial Intelligence](https://github.com/tirtharajdash/CS-F407_Artificial-Intelligence)
> **Aditya Nagarsekar · M P Ashish Bhat · Ragav Krishna Ramesh**
> [Report](Report.pdf) · [Presentation](Presentation.pdf)

A GPT-style Transformer language model trained from scratch on the ZINC database to generate novel drug-like molecules using the **SELFIES** molecular representation. The model learns a probability distribution over chemical space and samples new molecules autoregressively. A fine-tuning stage further biases generation toward synthesisable, high-QED drug candidates.

---

## Highlights

- **100% chemical validity** — guaranteed by construction via SELFIES encoding
- **12.7 M parameter** decoder-only Transformer, built entirely from scratch (no Hugging Face)
- Fine-tuning on a curated drug-like subset raises QED ≥ 0.84 rate from **27.6% → 68.6%** and SA ≤ 2.5 rate from **39.8% → 89.6%**
- Comprehensive interpretability analysis: logit-lens, attention head classification, layer ablation, and sampling sweeps

---

## Results

### Base model (4-layer, 12.7 M params, trained on 199k ZINC molecules)

| Metric | Value |
|---|---|
| Validity | 100% |
| Uniqueness | 100% |
| Novelty | 100% |
| Mean QED | 0.751 |
| Mean SA Score | 2.82 |
| Lipinski pass | 98.0% |
| QED ≥ 0.84 | 27.6% |
| SA ≤ 2.5 | 39.8% |
| Tanimoto diversity | ~0.87 |
| FCD | 3.92 |

### Base vs fine-tuned (fine-tuned for 5k steps on 12k drug-like molecules)

| Metric | Base | Fine-tuned | Δ |
|---|---|---|---|
| Mean QED | 0.751 | **0.857** | +14% |
| Mean SA Score | 2.82 | **2.09** | −26% |
| QED ≥ 0.84 | 27.6% | **68.6%** | +148% |
| SA ≤ 2.5 | 39.8% | **89.6%** | +125% |
| Lipinski pass | 98.0% | **99.4%** | +1.4 pp |
| Validity | 100% | 100% | — |

---

## Pretrained Checkpoints

Download the trained model checkpoints from Google Drive (no need to re-train):

**[Download checkpoints](https://drive.google.com/drive/folders/1FUE9_tLywtVjf0liE-cbkm7qiIgMgM-U?usp=sharing)**

Place them so the paths match:
```
runs/
├── zinc_selfies_4x512/checkpoints/ckpt_best.pt          # base model
└── zinc_selfies_4x512_druglike/checkpoints/ckpt_best.pt # fine-tuned model
```

---

## Installation

**Requirements:** Python ≥ 3.10, PyTorch ≥ 2.0, RDKit.

```bash
conda create -n molgen python=3.10 -y
conda activate molgen
conda install -c conda-forge rdkit -y

# macOS (MPS)
pip install torch torchvision torchaudio

# Linux / Windows (CUDA 12.1)
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

pip install selfies fcd matplotlib numpy pyyaml pytest jupyter py3Dmol
```

> **macOS (VS Code / Jupyter):** to permanently fix the `OMP: Error #15` crash, add a `sitecustomize.py` to the conda env:
> ```bash
> echo 'import os; os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")' \
>   >> $(python -c "import site; print(site.getsitepackages()[0])")/sitecustomize.py
> ```

### Demo notebook (VS Code)

Register the conda environment as a Jupyter kernel so VS Code can find it:

```bash
conda activate molgen
python -m ipykernel install --user --name molgen --display-name "Python (molgen)"
```

Then open `demo.ipynb`, select **Python (molgen)** as the kernel, and run all cells.

---

## Quick Start

```bash
# 1. Download ZINC (~249k molecules)
mkdir -p data/raw
curl -L https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv \
     -o data/raw/zinc_raw.csv
tail -n +2 data/raw/zinc_raw.csv | cut -d',' -f1 | tr -d '"' > data/raw/zinc_smiles.txt

# 2. Preprocess: SMILES → SELFIES, deduplicate, 80/10/10 split
python src/preprocess.py --input data/raw/zinc_smiles.txt --output_dir data/processed

# 3. Build vocabulary and encode sequences
python src/tokenizer.py --data_dir data/processed

# 4. Smoke test (~30 s)
python src/train.py --config configs/smoke.yaml --run_name smoke

# 5. Train base model (~8–12 h on Apple MPS, ~3–4 h on a single GPU)
python src/train.py --config configs/small.yaml --run_name zinc_selfies_4x512

# 6. Generate and evaluate
python src/sample.py \
  --checkpoint runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
  --num_samples 1000 --out_file runs/zinc_selfies_4x512/samples.txt

python src/evaluate.py \
  --samples runs/zinc_selfies_4x512/samples.txt \
  --train_data data/processed/train_selfies.txt
```

---

## Fine-tuning for Drug-likeness

```bash
# 1. Filter to drug-like subset (QED ≥ 0.6, SA ≤ 4.0, Lipinski Ro5)
python src/filter_druglike.py          # outputs data/processed_druglike/

# 2. Encode with the original vocabulary (must not rebuild — preserves token IDs)
python src/tokenizer.py --data_dir data/processed_druglike

# 3. Fine-tune (warm-started from base checkpoint)
python src/train.py \
  --config configs/finetune.yaml \
  --run_name zinc_selfies_4x512_druglike \
  --resume runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
  --reset_lr
```

Key differences from base training: learning rate 10× lower (3 × 10⁻⁵), stronger regularisation (dropout 0.15, weight decay 0.05), best checkpoint reached at step 1,300 of 5,000.

---

## LoRA Fine-tuning

Parameter-efficient fine-tuning via Low-Rank Adaptation (LoRA). Only the adapter weights (~0.5% of parameters) are trained; the base model is fully frozen.

```bash
# Fine-tune with LoRA (adapter-only, ~100k trainable params)
python src/finetune_lora.py \
  --config configs/lora_finetune.yaml \
  --run_name zinc_selfies_lora_druglike

# Merge adapter back into a full checkpoint for use with analysis scripts
python src/merge_lora_checkpoint.py \
  --adapter_ckpt runs/zinc_selfies_lora_druglike/checkpoints/lora_best.pt
```

**Config** (`configs/lora_finetune.yaml`): rank 16, alpha 32, applied to all attention projections (`W_q`, `W_k`, `W_v`, `W_o`). Learning rate 1 × 10⁻⁵, 8k steps on the drug-like subset.

The merged checkpoint is a standard `model_state_dict` compatible with `sample.py` and all analysis scripts.

---

## Analysis

A full interpretability and evaluation suite is available. Run everything at once:

```bash
python src/run_all_analysis.py --skip_fcd --out_dir runs/analysis_full --num_samples 500
python src/compute_fcd_posthoc.py   --analysis_dir runs/analysis_full
python src/compute_posthoc_extras.py --analysis_dir runs/analysis_full
python src/regenerate_plots.py      --analysis_dir runs/analysis_full
```

Or run individual scripts:

| Script | What it measures |
|---|---|
| `analyze_checkpoints.py` | Metric evolution across training checkpoints (init → best) |
| `analyze_layers.py` | Per-layer quality via layer ablation + logit-lens entropy |
| `analyze_autoregressive.py` | Prediction entropy at each generation step × layer depth |
| `analyze_attention.py` | Attention head classification and per-head heatmaps |
| `sweep_sampling.py` | Temperature × top-p grid search over generation quality |
| `compare_models.py` | Side-by-side property distributions: base vs fine-tuned |
| `compute_fcd_posthoc.py` | Fréchet ChemNet Distance on all saved sample files |
| `compute_posthoc_extras.py` | TPSA, Veber pass, ring count, NN Tanimoto similarity |

Re-run specific failed tasks:

```bash
python src/run_all_analysis.py --skip_fcd --only sweep_base sweep_finetuned
python src/run_all_analysis.py --skip_fcd --only layers_base --force   # force re-run
```

---

## Model Architecture

```
Input IDs  (B, T)
    ↓
Token Embedding  (vocab_size → d_model)   ← weight-tied with LM head
  + Positional Embedding  (learned, T positions)
    ↓  Dropout
[TransformerBlock × n_layers]
    ├── LayerNorm → Multi-head causal self-attention → residual
    └── LayerNorm → FFN: Linear(d→4d) → GELU → Linear(4d→d) → residual
    ↓
Final LayerNorm  →  LM Head  (d_model → vocab_size)
```

**Hyperparameters** (`configs/small.yaml`, primary run):

| | |
|---|---|
| Layers | 4 |
| d_model | 512 |
| Attention heads | 8 |
| FFN dimension | 2,048 |
| Context length | 128 tokens |
| Dropout | 0.10 |
| Positional encoding | Learned |
| **Total parameters** | **12.7 M** |

**Training** (`configs/small.yaml`):

| | Base | Fine-tune |
|---|---|---|
| Dataset | 199,565 ZINC molecules | 12,470 drug-like molecules |
| Steps | 47,300 (best at 45,000) | 5,000 (best at 1,300) |
| Batch size | 128 | 64 |
| Learning rate | 3 × 10⁻⁴ | 3 × 10⁻⁵ |
| LR schedule | Linear warmup (1k steps) + cosine decay | Linear warmup (50 steps) + cosine decay |
| Weight decay | 0.01 | 0.05 |
| Best val loss | 0.6066 (PPL 1.83) | 0.5153 |

---

## Repository Structure

```
.
├── configs/
│   ├── small.yaml          # Primary: 4L × 512d, 75k steps
│   ├── finetune.yaml       # Fine-tune: 4L × 512d, 5k steps, drug-like data
│   ├── lora_finetune.yaml  # LoRA fine-tune: rank-16 adapters, drug-like data
│   ├── base.yaml           # 8L × 512d (larger ablation)
│   └── smoke.yaml          # 2L × 64d — pipeline smoke test (~30 s)
│
├── src/
│   ├── model/
│   │   ├── attention.py            # Multi-head causal self-attention
│   │   ├── block.py                # Pre-norm Transformer block
│   │   └── transformer_lm.py      # Decoder-only LM: forward, generate, layer_probs
│   │
│   ├── preprocess.py               # SMILES → SELFIES, dedup, train/val/test split
│   ├── tokenizer.py                # SELFIES vocabulary + sequence encoding
│   ├── dataset.py                  # PyTorch Dataset (next-token prediction pairs)
│   ├── utils.py                    # Shared helpers: load_config, load_vocab, set_seed
│   ├── train.py                    # Training loop: warmup LR, AdamW, checkpointing
│   ├── sample.py                   # Autoregressive generation (temperature + top-p)
│   ├── evaluate.py                 # Validity, novelty, diversity, FCD metrics
│   ├── filter_druglike.py          # QED/SA/Lipinski filter for fine-tuning data
│   ├── finetune_lora.py            # LoRA adapter fine-tuning (parameter-efficient)
│   ├── merge_lora_checkpoint.py    # Merge LoRA adapter into full model checkpoint
│   │
│   ├── analyze_checkpoints.py      # Metric evolution across training checkpoints
│   ├── analyze_layers.py           # Layer ablation + logit-lens analysis
│   ├── analyze_autoregressive.py   # Step-wise entropy heatmap per layer depth
│   ├── analyze_attention.py        # Attention head classification + heatmaps
│   ├── compare_models.py           # Base vs fine-tuned property comparison
│   ├── sweep_sampling.py           # Temperature × top-p hyperparameter sweep
│   │
│   ├── run_all_analysis.py         # Master pipeline (crash-safe, done-file skip)
│   ├── compute_fcd_posthoc.py      # Post-hoc FCD on all saved sample files
│   ├── compute_posthoc_extras.py   # Post-hoc TPSA, Veber, NN Tanimoto
│   ├── regenerate_plots.py         # Re-render all plots from JSON
│   │
│   ├── plot_eval.py                # Loss curves + property distribution plots
│   ├── visualize_attention.py      # Per-head attention heatmap helpers
│   ├── visualize_layer_probs.py    # Logit-lens probability visualisation
│   ├── visualize_samples.py        # 2D molecule grid rendering
│   └── extract_generation_trace.py # Layer-by-layer generation trace for animation
│
├── tokenizer/                      # Standalone SMILES BPE tokenizer (experimental)
├── tests/                          # pytest suite (13 test files)
│
├── manim_animation/
│   └── molecule_generation.py      # Manim animation of the generation process
│
├── explore_data.ipynb              # Interactive dataset explorer
├── demo.ipynb                      # End-to-end demo: generate → evaluate → visualise
└── requirements.txt
```

---

## Design Notes

**Why SELFIES?** Every SELFIES string decodes to a chemically valid molecule by construction. This removes the need to handle invalid outputs and ensures validity is always 100%, letting evaluation focus on drug-likeness and diversity rather than syntactic correctness.

**Weight tying.** The token embedding matrix and the LM head output projection share weights. This reduces parameters and keeps the input/output token representations consistent.

**Logit-lens.** At each transformer block, the intermediate hidden state is projected through the final LayerNorm and LM head to produce a vocabulary distribution. This reveals how the model's token predictions evolve layer by layer without requiring separate probes.

**Post-hoc FCD.** FCD requires loading a separate ChemNet model (~30 s per call). It is skipped during generation and computed once across all saved sample files with `compute_fcd_posthoc.py`.

**Fine-tuning vocabulary.** The fine-tuning data must be encoded with the original `vocab.json`. Rebuilding the vocabulary would reassign token integer IDs and corrupt the pre-trained embeddings.

---

## Tests

```bash
pytest -v
```

Tests for `preprocess.py` and `evaluate.py` require RDKit and are automatically skipped if it is not installed.

---

## Acknowledgements

- **SELFIES** — [Krenn et al., 2020](https://iopscience.iop.org/article/10.1088/2632-2153/aba947)
- **ZINC database** — [Irwin et al., 2020](https://pubs.acs.org/doi/10.1021/acs.jcim.0c00675)
- **FCD** — [Preuer et al., 2018](https://pubs.acs.org/doi/10.1021/acs.jcim.8b00234)
- **QED** — [Bickerton et al., 2012](https://www.nature.com/articles/nchem.1243)
- **SA Score** — [Ertl & Schuffenhauer, 2009](https://jcheminf.biomedcentral.com/articles/10.1186/1758-2946-1-8)
