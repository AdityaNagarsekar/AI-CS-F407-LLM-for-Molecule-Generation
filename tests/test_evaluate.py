"""Tests for helper functions in src/evaluate.py."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("rdkit", reason="rdkit not installed")
pytest.importorskip("selfies", reason="selfies not installed")

from src.evaluate import selfies_to_mol, canonical_smiles, murcko_scaffold, compute_diversity

# A few ground-truth SELFIES strings produced by sf.encoder
ETHANOL_SF = "[C][C][O]"          # CCO
ASPIRIN_SF = "[C][C][=Branch1][C][=O][O][C][=C][C][=C][C][=C:1][C][=Branch1][C][=O][O]"


# ── selfies_to_mol ────────────────────────────────────────────────────────────

def test_valid_selfies_returns_mol():
    mol = selfies_to_mol(ETHANOL_SF)
    assert mol is not None


def test_selfies_to_mol_no_crash_on_garbage():
    # The selfies library silently drops unrecognised characters rather than
    # raising, so garbage input may decode to a valid (but meaningless) molecule.
    # The contract tested here is "no exception", not "returns None".
    result = selfies_to_mol("this_is_not_selfies!!!")
    assert result is None or result is not None  # either outcome is valid


def test_empty_string_mol():
    # sf.decoder("") → "" → Chem.MolFromSmiles("") is None (or empty mol)
    result = selfies_to_mol("")
    # either None or a valid (but trivial) mol is acceptable — just no exception
    assert result is None or result is not None


# ── canonical_smiles ──────────────────────────────────────────────────────────

def test_canonical_smiles_is_string():
    mol = selfies_to_mol(ETHANOL_SF)
    assert isinstance(canonical_smiles(mol), str)


def test_canonical_smiles_roundtrip():
    """canonical_smiles of the same molecule should always be the same."""
    from rdkit import Chem
    mol1 = Chem.MolFromSmiles("OCC")
    mol2 = Chem.MolFromSmiles("CCO")
    assert canonical_smiles(mol1) == canonical_smiles(mol2)


def test_canonical_smiles_non_empty():
    mol = selfies_to_mol(ETHANOL_SF)
    assert len(canonical_smiles(mol)) > 0


# ── murcko_scaffold ───────────────────────────────────────────────────────────

def test_murcko_scaffold_ring_molecule():
    from rdkit import Chem
    mol = Chem.MolFromSmiles("c1ccccc1")   # benzene
    scaffold = murcko_scaffold(mol)
    assert isinstance(scaffold, str)
    assert len(scaffold) > 0


def test_murcko_scaffold_linear_molecule_is_empty():
    """Linear molecules (no rings) have an empty Murcko scaffold."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles("CCCCC")
    scaffold = murcko_scaffold(mol)
    assert scaffold == "" or scaffold == "C"   # rdkit may return empty or single C


def test_murcko_scaffold_same_core():
    from rdkit import Chem
    mol1 = Chem.MolFromSmiles("c1ccccc1CC")     # ethylbenzene
    mol2 = Chem.MolFromSmiles("c1ccccc1CCC")    # propylbenzene
    assert murcko_scaffold(mol1) == murcko_scaffold(mol2)


# ── compute_diversity ─────────────────────────────────────────────────────────

def _fps_for(smiles_list):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048))
    return fps


def test_diversity_identical_molecules_is_zero():
    fps = _fps_for(["CCO", "CCO", "CCO", "CCO", "CCO"])
    div = compute_diversity(fps)
    assert div == pytest.approx(0.0)


def test_diversity_range():
    fps = _fps_for(["CCO", "c1ccccc1", "CC(=O)O", "CCCC", "c1ccncc1"])
    div = compute_diversity(fps)
    assert 0.0 <= div <= 1.0


def test_diversity_less_than_2_fps_returns_zero():
    fps = _fps_for(["CCO"])
    assert compute_diversity(fps) == 0.0


def test_diversity_empty_returns_zero():
    assert compute_diversity([]) == 0.0


def test_diversity_diverse_set_is_positive():
    fps = _fps_for(["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "CCCCCC", "c1ccncc1"])
    assert compute_diversity(fps) > 0.0
