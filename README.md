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
├── data/
│   ├── raw/                # Raw ZINC SMILES (not tracked)
│   ├── processed/          # Tokenized SELFIES datasets
│   └── vocab.json
│
├── src/
│   ├── preprocess.py       # SMILES cleaning + SELFIES conversion
│   ├── tokenizer.py
│   ├── dataset.py
│   ├── model/
│   │   ├── attention.py
│   │   ├── block.py
│   │   └── transformer_lm.py
│   ├── train.py
│   ├── sample.py
│   ├── evaluate.py
│   ├── plot_eval.py
│   └── utils.py
│
├── configs/
│   └── base.yaml
│
├── runs/
│   └── <run_name>/
│       ├── checkpoints/
│       ├── train_log.jsonl
│       ├── eval_log.jsonl
│       └── plots/
│
└── README.md
```

---

## ⚙️ Installation

### Requirements

* Python ≥ 3.9
* PyTorch ≥ 2.0
* RDKit
* selfies
* numpy, matplotlib

### Setup

```bash
conda create -n molgen python=3.10
conda activate molgen
conda install -c conda-forge rdkit
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install selfies matplotlib numpy
```

---

## Quickstart (Small Run)

This runs a small configuration end-to-end on a tiny subset to verify the pipeline.

```bash
python src/preprocess.py \
  --input data/raw/zinc_smiles.txt \
  --output_dir data/processed \
  --max_len 80 \
  --max_samples 50000

python src/tokenizer.py --data_dir data/processed

python src/train.py \
  --config configs/base.yaml \
  --run_name quickstart_small

python src/sample.py \
  --checkpoint runs/quickstart_small/checkpoints/ckpt.pt \
  --num_samples 1000 \
  --out_file runs/quickstart_small/samples.txt

python src/evaluate.py \
  --samples runs/quickstart_small/samples.txt \
  --train_data data/processed/train_selfies.txt
```

Expected outputs:

* `runs/quickstart_small/train_log.jsonl`
* `runs/quickstart_small/samples.txt`
* `runs/quickstart_small/eval_log.jsonl`

---

## Data Pipeline

### Step 1 — Download ZINC SMILES

Place raw SMILES file into:

```
data/raw/zinc_smiles.txt
```

Note: ZINC is a curated database with its own licensing and usage terms. Please use the dataset according to the ZINC license and cite it appropriately in academic work.

### Step 2 — Preprocess

```bash
python src/preprocess.py \
  --input data/raw/zinc_smiles.txt \
  --output_dir data/processed \
  --max_len 120
```

This performs:

* SMILES sanitization (RDKit)
* Deduplication
* Conversion to SELFIES
* Train/val/test split

---

## Tokenization

```bash
python src/tokenizer.py \
  --data_dir data/processed
```

Produces:

* `vocab.json`
* Tokenized datasets

---

## Model Architecture

| Parameter           | Value   |
| ------------------- | ------- |
| Layers              | 8       |
| d_model             | 512     |
| Heads               | 8       |
| FFN dim             | 2048    |
| Context length      | 256     |
| Dropout             | 0.1     |
| Positional encoding | Learned |

---

## Training

```bash
python src/train.py \
  --config configs/base.yaml \
  --run_name zinc_selfies_8x512
```

Training logs:

```
runs/zinc_selfies_8x512/train_log.jsonl
```

Tip: If you want to override config values from the CLI, see `configs/base.yaml` for available fields.

---

## Sampling Molecules

```bash
python src/sample.py \
  --checkpoint runs/zinc_selfies_8x512/checkpoints/ckpt.pt \
  --num_samples 10000 \
  --temperature 1.0 \
  --top_p 0.9 \
  --out_file runs/zinc_selfies_8x512/samples.txt
```

---

## Evaluation

```bash
python src/evaluate.py \
  --samples runs/zinc_selfies_8x512/samples.txt \
  --train_data data/processed/train_selfies.txt
```

Computes:

| Metric                  | Meaning                |
| ----------------------- | ---------------------- |
| Validity                | % chemically valid     |
| Uniqueness              | % unique molecules     |
| Novelty                 | % not in training set  |
| QED                     | Drug-likeness          |
| MW / logP distributions | Chemical realism       |
| Tanimoto diversity      | Structural diversity   |
| Scaffold novelty        | Core structure novelty |

---

## Plotting Results

```bash
python src/plot_eval.py --run_dir runs/zinc_selfies_8x512
```

Produces:

* Loss curves
* Property distribution overlays
* Diversity histograms

---

## Common Issues

* RDKit install errors: Prefer conda-forge (`conda install -c conda-forge rdkit`) over pip.
* CUDA mismatch: Install PyTorch with the CUDA version that matches your driver.
* `xFormers`/Flash attention: Optional and may require specific PyTorch/CUDA versions.

## ⚙️ Performance Experiments (Optional)

To compare attention implementations:

| Variant  | Change                               |
| -------- | ------------------------------------ |
| Baseline | Manual attention                     |
| xFormers | Memory-efficient attention           |
| Flash    | PyTorch scaled_dot_product_attention |

Track:

* Tokens/sec
* Memory usage
* Val loss at equal tokens
* Quality metrics

---

## Final Checklist

### Data

* [ ] ZINC SMILES downloaded
* [ ] Data cleaned & deduplicated
* [ ] Converted to SELFIES
* [ ] Train/val/test split saved

### Tokenization

* [ ] Vocabulary built
* [ ] Datasets encoded to IDs

### Model

* [ ] Attention implemented from scratch
* [ ] Transformer block verified
* [ ] Causal masking tested

### Training

* [ ] Training loop runs stably
* [ ] Loss decreases
* [ ] Checkpoints saved

### Generation

* [ ] Sampling works
* [ ] SELFIES decode to molecules

### Evaluation

* [ ] Validity computed
* [ ] Uniqueness computed
* [ ] Novelty computed
* [ ] Property distributions plotted
* [ ] Diversity metrics computed

### Report

* [ ] Architecture documented
* [ ] Hyperparameters listed
* [ ] Training curves plotted
* [ ] Evaluation results summarized
* [ ] Example molecules shown

### Bonus (optional)

* [ ] Conditional generation
* [ ] Best-of-K reranking
* [ ] Attention speed comparison

---

## Summary

This project demonstrates that a **Transformer trained purely on molecular strings** can learn chemical structure and generate **novel, valid, and drug-like molecules**. It connects **language modeling** with **computational chemistry**, showing how LLM techniques extend beyond text into scientific domains.

---
