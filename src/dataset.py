import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


class SelfiesDataset(Dataset):
    """
    Loads pre-encoded SELFIES sequences (list of token-ID lists) and returns
    (input, target) pairs for next-token prediction.

    Each sequence is expected to start with BOS and end with EOS (added by the
    tokenizer step).  We truncate to max_seq_len+1 tokens so the model always
    sees at most max_seq_len input tokens.
    """

    def __init__(self, encoded_path: str, max_seq_len: int, pad_id: int = 0):
        self.sequences: list[list[int]] = json.loads(
            Path(encoded_path).read_text(encoding="utf-8")
        )
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Slice max_seq_len+1 so that after the one-position shift we still
        # get exactly max_seq_len input/target tokens.
        seq = self.sequences[idx][: self.max_seq_len + 1]
        x = seq[:-1]   # input:  BOS … token_{T-1}
        y = seq[1:]    # target: token_1 … EOS  (predict next token at every step)
        pad_len = self.max_seq_len - len(x)
        x = x + [self.pad_id] * pad_len
        y = y + [self.pad_id] * pad_len
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)
