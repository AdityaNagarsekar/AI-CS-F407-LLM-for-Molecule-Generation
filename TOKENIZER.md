# LLM-FROM-SCRATCH

## Train tokenizer

```bash
python -m tokenizer.train_tokenizer --input-dir data --vocab-size 128 --output-dir tokenizer/artifacts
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
