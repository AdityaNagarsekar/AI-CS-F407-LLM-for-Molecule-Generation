# Molecule Generation with a From-Scratch Transformer LLM

This project implements a **decoder-only Transformer language model from scratch** and applies it to **de novo molecular generation**. The model is trained on molecules from the ZINC database, represented as **SELFIES strings**, and evaluated using standard cheminformatics metrics.

The goal is to treat **molecules as a language**, learn the statistical structure of chemical space, and generate **novel, valid, and drug-like molecules**.

---

## Project Overview

| Component      | Description                                             |
| -------------- | ------------------------------------------------------- |
| Model          | Decoder-only Transformer (GPT-style) built from scratch |
| Representation | SELFIES (robust molecular string format)                |
| Dataset        | ZINC drug-like molecules                                |
| Task           | Unconditional molecule generation                       |
| Evaluation     | Validity, novelty, diversity, and drug-likeness metrics |

---

## Concept

Molecules are converted from graphs → **SMILES** → **SELFIES**, then modeled as token sequences.
The Transformer learns:

$$
P(\text{molecule}) = \prod_t P(x_t \mid x_{<t})
$$

Generation samples new molecules from this learned distribution.

---

## Repository Structure

```
.
├── configs/
│   ├── base.yaml           # Full training config (8L × 512d)
│   └── smoke.yaml          # Minimal config for pipeline verification
│
├── src/
│   ├── preprocess.py           # SMILES cleaning + SELFIES conversion
│   ├── tokenizer.py            # SELFIES vocab + encoding
│   ├── dataset.py              # PyTorch Dataset for encoded sequences
│   ├── model/
│   │   ├── attention.py        # From-scratch multi-head causal attention
│   │   ├── block.py            # Transformer block (pre-norm)
│   │   └── transformer_lm.py  # Full decoder-only LM
│   ├── train.py                # Training loop
│   ├── sample.py               # Molecule generation
│   ├── evaluate.py             # Validity, novelty, diversity, FCD metrics
│   ├── plot_eval.py            # Loss curves + property distributions
│   ├── visualize_attention.py  # Attention heatmaps (per-head + mean)
│   ├── visualize_layer_probs.py  # Logit-lens: token probability across layers
│   ├── visualize_data.py       # Browse & render dataset molecules
│   └── utils.py
│
├── explore_data.ipynb      # Interactive dataset explorer (2D/3D molecules, properties)
├── demo.ipynb              # End-to-end demo: generate → evaluate → visualize
│
├── tokenizer/              # SMILES BPE tokenizer (standalone)
│
├── tests/                  # pytest test suite
│
├── data/
│   ├── raw/                # Raw ZINC SMILES (not tracked)
│   └── processed/          # Tokenized SELFIES datasets (not tracked)
│
└── runs/
    └── <run_name>/
        ├── run_info.json       # Config snapshot, device, param count, timings
        ├── train_log.jsonl     # Per-step: loss, perplexity, grad_norm, lr, tok/s
        ├── val_log.jsonl       # Per-eval: val_loss, val_perplexity
        ├── checkpoints/
        │   ├── ckpt.pt         # Symlink → latest checkpoint
        │   ├── ckpt_best.pt    # Best validation loss checkpoint
        │   └── ckpt_NNNNNNN.pt # Periodic checkpoints
        └── plots/
            ├── loss_curve.png
            ├── property_distributions.png
            ├── eval_metrics.png
            └── attention/      # Attention heatmaps (visualize_attention.py)
```

---

## Installation

### Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.0
- RDKit
- selfies
- numpy, matplotlib, pyyaml

### macOS

```bash
conda create -n molgen python=3.10
conda activate molgen
conda install -c conda-forge rdkit
pip install torch torchvision torchaudio
pip install selfies fcd scipy matplotlib numpy pyyaml pytest pytest-cov jupyter py3Dmol
```

### Linux

```bash
conda create -n molgen python=3.10
conda activate molgen
conda install -c conda-forge rdkit
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install selfies fcd scipy matplotlib numpy pyyaml pytest pytest-cov jupyter py3Dmol
```

### Windows

```powershell
conda create -n molgen python=3.10
conda activate molgen
conda install -c conda-forge rdkit
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install selfies fcd scipy matplotlib numpy pyyaml pytest pytest-cov jupyter py3Dmol
```

> **Note for macOS:** The environment variable `KMP_DUPLICATE_LIB_OK=TRUE` may be needed if you hit an OpenMP conflict:
> ```bash
> export KMP_DUPLICATE_LIB_OK=TRUE
> ```

---

## Full Training Pipeline

### Step 1 — Download ZINC SMILES

**macOS / Linux:**
```bash
curl -L https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv \
     -o data/raw/zinc_raw.csv
tail -n +2 data/raw/zinc_raw.csv | cut -d',' -f1 | tr -d '"' > data/raw/zinc_smiles.txt
```

**Windows (PowerShell):**
```powershell
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv" -OutFile "data\raw\zinc_raw.csv"
(Get-Content "data\raw\zinc_raw.csv" | Select-Object -Skip 1) -replace '"', '' | ForEach-Object { ($_ -split ',')[0] } | Set-Content "data\raw\zinc_smiles.txt"
```

Verify:
```bash
wc -l data/raw/zinc_smiles.txt   # expect ~249,000
head -3 data/raw/zinc_smiles.txt # should be clean SMILES, no quotes
```

---

### Step 2 — Preprocess

Sanitize with RDKit, convert to SELFIES, deduplicate, split 80/10/10.

```bash
python src/preprocess.py \
  --input data/raw/zinc_smiles.txt \
  --output_dir data/processed \
  --max_len 120 \
  --max_samples 250000
```

Produces: `data/processed/{train,val,test}_selfies.txt`

---

### Step 3 — Tokenize

Build vocab from SELFIES symbols, encode all splits to integer ID sequences.

```bash
python src/tokenizer.py --data_dir data/processed
```

Produces: `data/processed/vocab.json`, `encoded_{train,val,test}.json`

---

### Step 4 — Train

```bash
python src/train.py \
  --config configs/base.yaml \
  --run_name zinc_selfies_8x512
```

Each run creates `runs/<run_name>/` containing:
- `run_info.json` — config, device, param count, start/end timestamps
- `train_log.jsonl` — step, loss, perplexity, grad_norm, lr, tok/s
- `val_log.jsonl` — step, val_loss, val_perplexity
- `checkpoints/ckpt.pt` — latest checkpoint (symlink)
- `checkpoints/ckpt_best.pt` — best validation loss checkpoint

**Resume from checkpoint:**
```bash
python src/train.py \
  --config configs/base.yaml \
  --run_name zinc_selfies_8x512 \
  --resume runs/zinc_selfies_8x512/checkpoints/ckpt.pt
```

**Quick smoke test** (verify the pipeline in ~30 seconds):
```bash
python src/train.py --config configs/smoke.yaml --run_name smoke
```

---

### Step 5 — Sample Molecules

```bash
python src/sample.py \
  --checkpoint runs/zinc_selfies_8x512/checkpoints/ckpt_best.pt \
  --num_samples 1000 \
  --temperature 1.0 \
  --top_p 0.9 \
  --out_file runs/zinc_selfies_8x512/samples.txt
```

---

### Step 6 — Evaluate

```bash
python src/evaluate.py \
  --samples runs/zinc_selfies_8x512/samples.txt \
  --train_data data/processed/train_selfies.txt
```

Computes and saves to `runs/zinc_selfies_8x512/eval_log.jsonl`:

| Metric              | Description                               |
| ------------------- | ----------------------------------------- |
| Validity            | % chemically valid molecules              |
| Uniqueness          | % unique molecules                        |
| Novelty             | % not in training set                     |
| QED                 | Drug-likeness score                       |
| MW / logP           | Chemical realism distributions            |
| Tanimoto diversity  | Mean pairwise structural diversity        |
| Scaffold novelty    | % novel Murcko scaffolds                  |
| FCD                 | Fréchet ChemNet Distance (lower = better) |

---

### Step 7 — Plot

```bash
python src/plot_eval.py --run_dir runs/zinc_selfies_8x512
```

Saves to `runs/zinc_selfies_8x512/plots/`:
- `loss_curve.png` — train/val loss, perplexity, gradient norm
- `property_distributions.png` — QED / MW / logP histograms
- `eval_metrics.png` — bar chart of all evaluation metrics

---

### Step 8 — Visualise Attention

```bash
python src/visualize_attention.py \
  --checkpoint runs/zinc_selfies_8x512/checkpoints/ckpt_best.pt \
  --selfies "[C][C][O]" \
  --out_dir runs/zinc_selfies_8x512/plots/attention
```

Saves to `--out_dir`:
- `attn_mean.png` — mean attention across all layers and heads
- `attn_layer_mean.png` — mean per layer (one panel each)
- `attn_layer*_head*.png` — per-head heatmaps (add `--all_heads`)

---

### Step 9 — Logit Lens (Layer Probability Visualisation)

Shows how the model's token predictions evolve across layers (logit lens).

```bash
python src/visualize_layer_probs.py \
  --checkpoint runs/zinc_selfies_8x512/checkpoints/ckpt_best.pt \
  --selfies "[C][Branch1][C][O][C]" \
  --out_dir runs/zinc_selfies_8x512/plots/layer_probs
```

Saves to `--out_dir`:
- `layer_probs_pos<P>.png` — top-K token probabilities across layers for each position
- `layer_toptoken_heatmap.png` — top-1 predicted token per (layer, position)
- `layer_entropy.png` — Shannon entropy heatmap showing confidence per layer

---

## Full One-Liner Chain

```bash
python src/preprocess.py --input data/raw/zinc_smiles.txt --output_dir data/processed --max_len 120 && \
python src/tokenizer.py --data_dir data/processed && \
python src/train.py --config configs/base.yaml --run_name zinc_selfies_8x512 && \
python src/sample.py --checkpoint runs/zinc_selfies_8x512/checkpoints/ckpt_best.pt --num_samples 1000 --out_file runs/zinc_selfies_8x512/samples.txt && \
python src/evaluate.py --samples runs/zinc_selfies_8x512/samples.txt --train_data data/processed/train_selfies.txt && \
python src/plot_eval.py --run_dir runs/zinc_selfies_8x512
```

---

## Model Architecture

| Parameter           | Value   |
| ------------------- | ------- |
| Layers              | 8       |
| d_model             | 512     |
| Heads               | 8       |
| FFN dim             | 2048    |
| Context length      | 128     |
| Dropout             | 0.1     |
| Positional encoding | Learned |

---

## Running Tests

```bash
pytest -v
```

The `test_preprocess.py` and `test_evaluate.py` tests require RDKit and are automatically skipped if it is not installed.

---

## Common Issues

| Problem | Fix |
| --- | --- |
| `OMP: Error #15` (OpenMP conflict on macOS) | `export KMP_DUPLICATE_LIB_OK=TRUE` |
| `No module named 'rdkit'` | `conda install -c conda-forge rdkit` |
| `pin_memory` warning on MPS | Harmless — ignored automatically |
| CUDA mismatch | Install PyTorch matching your driver version |

---

## Final Checklist

### Data
- [ ] ZINC SMILES downloaded and quotes stripped
- [ ] Data cleaned & deduplicated
- [ ] Converted to SELFIES
- [ ] Train/val/test split saved

### Tokenization
- [ ] Vocabulary built (`vocab.json`)
- [ ] Datasets encoded to IDs (`encoded_*.json`)

### Model
- [ ] Attention implemented from scratch
- [ ] Causal masking verified (tests pass)
- [ ] Transformer block verified
- [ ] Weight tying confirmed

### Training
- [ ] Smoke test passes (`configs/smoke.yaml`)
- [ ] Loss decreases during full training
- [ ] `run_info.json`, `train_log.jsonl`, `val_log.jsonl` written
- [ ] `ckpt_best.pt` saved

### Generation
- [ ] Sampling produces SELFIES strings
- [ ] SELFIES decode to valid molecules

### Evaluation
- [ ] Validity, uniqueness, novelty computed
- [ ] QED, MW, logP distributions computed
- [ ] Tanimoto diversity computed
- [ ] Scaffold novelty computed
- [ ] FCD computed

### Visualisation
- [ ] Loss/perplexity/grad_norm curves plotted
- [ ] Property distributions plotted
- [ ] Attention heatmaps generated
- [ ] Logit-lens layer probability plots generated
- [ ] Dataset molecules explored (`explore_data.ipynb`)
- [ ] End-to-end demo run (`demo.ipynb`)

### Report
- [ ] Architecture documented
- [ ] Hyperparameters listed
- [ ] Training curves shown
- [ ] Evaluation results summarised
- [ ] Example molecules shown

### Bonus (optional)
- [ ] Conditional generation
- [ ] Best-of-K reranking
- [ ] Attention speed comparison (manual vs Flash)

---

## Summary

This project demonstrates that a **Transformer trained purely on molecular strings** can learn chemical structure and generate **novel, valid, and drug-like molecules**. It connects **language modeling** with **computational chemistry**, showing how LLM techniques extend beyond text into scientific domains.
