import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("rdkit", reason="rdkit not installed")
pytest.importorskip("selfies", reason="selfies not installed")

from src.preprocess import smiles_to_selfies


def test_valid_smiles_returns_selfies():
    result = smiles_to_selfies("CCO")
    assert result is not None
    assert result.startswith("[")


def test_canonical_smiles_roundtrips():
    # Two representations of the same molecule should give the same SELFIES
    a = smiles_to_selfies("OCC")
    b = smiles_to_selfies("CCO")
    assert a == b


def test_invalid_smiles_returns_none():
    assert smiles_to_selfies("not_a_smiles!!!") is None


def test_empty_string_returns_none():
    assert smiles_to_selfies("") is None


def test_aromatic_ring():
    result = smiles_to_selfies("c1ccccc1")
    assert result is not None


def test_charged_atom():
    result = smiles_to_selfies("C[NH3+]")
    assert result is not None


def test_complex_drug_like():
    # Aspirin
    result = smiles_to_selfies("CC(=O)Oc1ccccc1C(=O)O")
    assert result is not None


def test_main_pipeline(tmp_path):
    """Integration: preprocess.py main() produces train/val/test splits."""
    import subprocess, sys
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_dir = tmp_path / "processed"

    # Write 20 valid SMILES
    smiles = ["CCO", "CCC", "CCCO", "CCCN", "c1ccccc1",
              "CC(=O)O", "CCN", "CCF", "CCCl", "CCBr",
              "CCCC", "CCCCO", "CCCCN", "CC(C)O", "CC(N)=O",
              "c1ccncc1", "CCC(=O)O", "c1ccc(O)cc1", "CCOC", "CCNCC"]
    raw_file = raw_dir / "test.smi"
    raw_file.write_text("\n".join(smiles), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "src/preprocess.py",
         "--input", str(raw_file),
         "--output_dir", str(out_dir),
         "--val_frac", "0.2",
         "--test_frac", "0.2"],
        capture_output=True, text=True,
        cwd=str(Path(__file__).resolve().parents[1]),
    )
    assert result.returncode == 0, result.stderr

    for split in ("train", "val", "test"):
        p = out_dir / f"{split}_selfies.txt"
        assert p.exists(), f"Missing {p}"
        lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(lines) > 0

    # Total lines should equal input (minus any invalid/duplicates)
    total = sum(
        len([l for l in (out_dir / f"{s}_selfies.txt").read_text(encoding="utf-8").splitlines() if l.strip()])
        for s in ("train", "val", "test")
    )
    assert total == len(smiles)


def test_header_line_skipped(tmp_path):
    """Lines starting with 'smiles' (case-insensitive) are treated as headers."""
    import subprocess, sys
    raw_file = tmp_path / "test.smi"
    raw_file.write_text("SMILES\nCCO\nCCC\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    result = subprocess.run(
        [sys.executable, "src/preprocess.py",
         "--input", str(raw_file),
         "--output_dir", str(out_dir),
         "--val_frac", "0.0",
         "--test_frac", "0.0"],
        capture_output=True, text=True,
        cwd=str(Path(__file__).resolve().parents[1]),
    )
    assert result.returncode == 0, result.stderr
    train = (out_dir / "train_selfies.txt").read_text(encoding="utf-8").splitlines()
    assert len([l for l in train if l.strip()]) == 2
