import json
from collections import Counter
from pathlib import Path

from .pretokenize import pretokenize_smiles
from .special_tokens import BOS, EOS, SPECIAL_TOKENS, UNK


def _merge(tokens: list[str], pair: tuple[str, str]) -> list[str]:
    out = []
    i = 0
    merged = pair[0] + pair[1]
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
            out.append(merged)
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


class SmilesTokenizer:
    def __init__(self, vocab_size: int = 256):
        self.vocab_size = vocab_size
        self.merges: list[tuple[str, str]] = []
        self.id_to_token = list(SPECIAL_TOKENS)
        self.token_to_id = {t: i for i, t in enumerate(self.id_to_token)}

    def train_from_folder(
        self,
        folder_path,
        max_files: int | None = None,
        max_lines_per_file: int | None = None,
    ):
        smiles_list = []
        files_read = 0
        for path in sorted(Path(folder_path).glob("*.smi")):
            if max_files is not None and files_read >= max_files:
                break
            with path.open(encoding="utf-8") as handle:
                lines_read = 0
                for line in handle:
                    if max_lines_per_file is not None and lines_read >= max_lines_per_file:
                        break
                    parts = line.split()
                    if parts and parts[0].lower() != "smiles":
                        smiles_list.append(parts[0])
                        lines_read += 1
            files_read += 1
        if not smiles_list:
            raise ValueError("no SMILES found")
        return self.train_from_smiles_list(smiles_list)

    def train_from_smiles_list(self, smiles_list: list[str]):
        smiles_list = [smiles.strip() for smiles in smiles_list if smiles.strip()]
        if not smiles_list:
            raise ValueError("no SMILES to train on")
        sequences = [pretokenize_smiles(smiles) for smiles in smiles_list]
        base_tokens = sorted({t for seq in sequences for t in seq})
        min_vocab_size = len(SPECIAL_TOKENS) + len(base_tokens)
        if self.vocab_size < min_vocab_size:
            raise ValueError(
                f"vocab_size={self.vocab_size} is too small; need at least {min_vocab_size}"
            )
        self.merges = []
        while min_vocab_size + len(self.merges) < self.vocab_size:
            counts = Counter((seq[i], seq[i + 1]) for seq in sequences for i in range(len(seq) - 1))
            if not counts:
                break
            pair, count = min(counts.items(), key=lambda item: (-item[1], item[0]))
            if count < 2:
                break
            sequences = [_merge(seq, pair) for seq in sequences]
            self.merges.append(pair)
        self.id_to_token = list(dict.fromkeys([*SPECIAL_TOKENS, *base_tokens, *(a + b for a, b in self.merges)]))
        self.token_to_id = {t: i for i, t in enumerate(self.id_to_token)}
        return self

    def tokenize(self, smiles: str) -> list[str]:
        tokens = pretokenize_smiles(smiles)
        for pair in self.merges:
            tokens = _merge(tokens, pair)
        return tokens

    def encode(self, smiles: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        tokens = self.tokenize(smiles)
        if add_bos:
            tokens = [BOS, *tokens]
        if add_eos:
            tokens = [*tokens, EOS]
        return self.convert_tokens_to_ids(tokens)

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        tokens = self.convert_ids_to_tokens(token_ids)
        if skip_special_tokens:
            tokens = [t for t in tokens if t not in SPECIAL_TOKENS]
        return "".join(tokens)

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        unk = self.token_to_id[UNK]
        return [self.token_to_id.get(token, unk) for token in tokens]

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self.id_to_token[i] if 0 <= i < len(self.id_to_token) else UNK for i in ids]

    def save(self, path_or_dir):
        path = Path(path_or_dir)
        if path.suffix:
            path = path.parent
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(
            json.dumps({"vocab_size": self.vocab_size}, indent=2) + "\n",
            encoding="utf-8",
        )
        (path / "vocab.json").write_text(
            json.dumps(self.id_to_token, indent=2) + "\n",
            encoding="utf-8",
        )
        (path / "merges.json").write_text(
            json.dumps(self.merges, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path_or_dir):
        path = Path(path_or_dir)
        if path.is_file() or path.suffix:
            path = path.parent
        tokenizer = cls(json.loads((path / "config.json").read_text(encoding="utf-8")).get("vocab_size", len(SPECIAL_TOKENS)))
        tokenizer.id_to_token = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
        tokenizer.token_to_id = {t: i for i, t in enumerate(tokenizer.id_to_token)}
        tokenizer.merges = [tuple(pair) for pair in json.loads((path / "merges.json").read_text(encoding="utf-8"))]
        return tokenizer
