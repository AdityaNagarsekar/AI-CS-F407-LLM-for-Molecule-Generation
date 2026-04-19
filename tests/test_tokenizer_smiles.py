"""Tests for the BPE-based SMILES tokenizer in tokenizer/ (not src/tokenizer.py).

tokenizer/ is a separate, learnable BPE tokenizer that operates on raw SMILES
strings. src/tokenizer.py is the simpler SELFIES symbol tokenizer used for
actual model training. Both coexist in the repo.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tokenizer.pretokenize import pretokenize_smiles
from tokenizer.special_tokens import BOS, EOS, UNK
from tokenizer.tokenizer import SmilesTokenizer


def test_bracket_expressions_stay_intact():
    assert pretokenize_smiles("C[NH3+]") == ["C", "[NH3+]"]
    assert pretokenize_smiles("[C@H](O)[O-]") == ["[C@H]", "(", "O", ")", "[O-]"]


def test_cl_and_br_stay_intact():
    assert pretokenize_smiles("ClCBr") == ["Cl", "C", "Br"]


def test_percent_ring_closure_is_one_token():
    assert pretokenize_smiles("C%12CCCCC%12") == ["C", "%12", "C", "C", "C", "C", "C", "%12"]


def test_unclosed_bracket_raises():
    with pytest.raises(ValueError):
        pretokenize_smiles("C[NH3+")


def test_encode_decode_roundtrip():
    smiles = "N[C@@H](CC1=CC=CC=C1)C(O)=O"
    tokenizer = SmilesTokenizer(32).train_from_smiles_list([smiles, smiles, "CCO", "ClCBr"])
    assert tokenizer.decode(tokenizer.encode(smiles)) == smiles


def test_bos_eos_insertion():
    tokenizer = SmilesTokenizer(16).train_from_smiles_list(["CCO", "CCO"])
    tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode("CCO", add_bos=True, add_eos=True))
    assert tokens[0] == BOS and tokens[-1] == EOS


def test_unknown_token_maps_to_unk():
    tokenizer = SmilesTokenizer(16).train_from_smiles_list(["CCO", "CCO"])
    assert tokenizer.convert_ids_to_tokens(tokenizer.encode("N")) == [UNK]


def test_save_load_preserves_behavior(tmp_path):
    tokenizer = SmilesTokenizer(16).train_from_smiles_list(["CCO", "CCO", "ClCBr"])
    tokenizer.save(tmp_path / "artifacts")
    loaded = SmilesTokenizer.load(tmp_path / "artifacts")
    assert loaded.encode("ClCBr") == tokenizer.encode("ClCBr")
    assert loaded.decode(loaded.encode("CCO")) == "CCO"


def test_training_is_deterministic():
    smiles = ["CCO", "CCO", "CCN", "CCN", "ClCBr", "C%12CCCCC%12"]
    a = SmilesTokenizer(16).train_from_smiles_list(smiles)
    b = SmilesTokenizer(16).train_from_smiles_list(smiles)
    assert a.merges == b.merges
    assert a.id_to_token == b.id_to_token
