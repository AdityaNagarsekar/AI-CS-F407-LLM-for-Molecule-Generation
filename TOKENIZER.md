# LLM-FROM-SCRATCH

## Train tokenizer

```bash
python tokenizer/train_tokenizer.py --data_dir data --vocab-size 128 --output-dir tokenizer/artifacts
```

## Quick Debug Training

To quickly verify that tokenizer training is working on a small subset of the dataset:

```bash
python tokenizer/train_tokenizer.py --data_dir data --max_files 3 --max_lines_per_file 1000
```

## Run tests

```bash
pytest -q
```

Or only the tokenizer tests:

```bash
pytest -q tests/test_tokenizer_smiles.py
```

## Load saved tokenizer

Use the saved artifacts in `tokenizer/artifacts` instead of retraining:

```python
from tokenizer.tokenizer import SmilesTokenizer

tok = SmilesTokenizer.load("tokenizer/artifacts")
print(tok.encode("C[C@H](N)C(=O)O"))
print(tok.decode(tok.encode("C[C@H](N)C(=O)O")))
```
