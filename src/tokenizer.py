"""
Build a SELFIES vocabulary from the training split and encode all splits to
integer-ID sequences.  Vocab is derived purely from SELFIES symbols (no BPE
needed — each SELFIES token like [C], [=N], [Branch1] is already atomic).

Usage:
    python src/tokenizer.py --data_dir data/processed

Outputs (written to --data_dir):
    vocab.json           list of tokens, index == token ID
    encoded_train.json   list of token-ID lists (with BOS/EOS)
    encoded_val.json
    encoded_test.json
"""
import argparse
import json
import sys
from pathlib import Path

import selfies as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PAD, UNK, BOS, EOS = "<PAD>", "<UNK>", "<BOS>", "<EOS>"
# Special tokens always occupy IDs 0–3; PAD=0 must stay at index 0 because
# nn.Embedding(padding_idx=0) zeros that row during training.
SPECIAL_TOKENS: list[str] = [PAD, UNK, BOS, EOS]


def split_selfies(selfies_str: str) -> list[str]:
    return list(sf.split_selfies(selfies_str))


def build_vocab(selfies_list: list[str]) -> list[str]:
    symbols: set[str] = set()
    for s in selfies_list:
        symbols.update(split_selfies(s))
    # sorted() makes the vocab order deterministic across Python runs (sets are unordered).
    return list(SPECIAL_TOKENS) + sorted(symbols)


def encode(selfies_str: str, token_to_id: dict[str, int], *, add_bos: bool = True, add_eos: bool = True) -> list[int]:
    unk_id = token_to_id[UNK]
    ids = [token_to_id.get(sym, unk_id) for sym in split_selfies(selfies_str)]
    if add_bos:
        ids = [token_to_id[BOS]] + ids
    if add_eos:
        ids = ids + [token_to_id[EOS]]
    return ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/processed")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    train_file = data_dir / "train_selfies.txt"
    train_selfies = [s for s in train_file.read_text(encoding="utf-8").splitlines() if s.strip()]
    print(f"Building vocab from {len(train_selfies):,} training SELFIES ...")

    vocab = build_vocab(train_selfies)
    token_to_id = {t: i for i, t in enumerate(vocab)}
    print(f"Vocab size: {len(vocab)}")

    vocab_path = data_dir / "vocab.json"
    vocab_path.write_text(json.dumps(vocab, separators=(",", ":")), encoding="utf-8")
    print(f"Saved vocab -> {vocab_path}")

    for split in ("train", "val", "test"):
        split_file = data_dir / f"{split}_selfies.txt"
        if not split_file.exists():
            continue
        selfies_list = [s for s in split_file.read_text(encoding="utf-8").splitlines() if s.strip()]
        encoded = [encode(s, token_to_id) for s in selfies_list]
        out_path = data_dir / f"encoded_{split}.json"
        out_path.write_text(json.dumps(encoded, separators=(",", ":")), encoding="utf-8")
        print(f"  Encoded {len(encoded):>7,} SELFIES -> {out_path}")


if __name__ == "__main__":
    main()
