import torch
import torch.nn as nn

from .block import TransformerBlock


class TransformerLM(nn.Module):
    """
    Decoder-only Transformer language model (GPT-style) with learned positional
    embeddings and weight-tied input/output embeddings.

    Architecture per README:
        Layers   : 8
        d_model  : 512
        Heads    : 8
        FFN dim  : 2048
        Context  : 256
        Dropout  : 0.1
        Positional: Learned
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 8,
        ffn_dim: int = 2048,
        max_seq_len: int = 256,
        dropout: float = 0.1,
        pad_id: int = 0,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: share token embedding and output projection weights
        self.lm_head.weight = self.token_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        # std=0.02 matches GPT-2; keeps activations well-scaled at init for deep nets.
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Skip the weight-tied head — its weight is token_emb.weight and
                # will be initialised (including pad zeroing) when we visit token_emb.
                if module.weight is self.token_emb.weight:
                    continue
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
                if module.padding_idx is not None:
                    # Zero the pad vector so PAD tokens contribute zero to the sum.
                    module.weight.data[module.padding_idx].zero_()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: (B, T) token IDs, T <= max_seq_len
        Returns:
            logits: (B, T, vocab_size)
        """
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device)
        x = self.drop(self.token_emb(input_ids) + self.pos_emb(positions))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)

    @torch.no_grad()
    def layer_probs(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Logit-lens: run the input through each block and project the intermediate
        hidden state to vocabulary probabilities using the shared ln_f + lm_head.

        This lets you see how the model's token predictions evolve layer by layer
        (layer 0 = after embedding only, layer k = after k transformer blocks).

        Args:
            input_ids: (B, T)
        Returns:
            probs: (n_layers + 1, B, T, vocab_size)
                   index 0 = embedding layer, index k = after block k-1
        """
        self.eval()
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device)
        x = self.token_emb(input_ids) + self.pos_emb(positions)  # no dropout for analysis

        all_probs: list[torch.Tensor] = []

        # Layer 0: embedding only (before any attention)
        logits0 = self.lm_head(self.ln_f(x))
        all_probs.append(torch.softmax(logits0, dim=-1))

        for block in self.blocks:
            x = block(x)
            logits = self.lm_head(self.ln_f(x))
            all_probs.append(torch.softmax(logits, dim=-1))

        return torch.stack(all_probs, dim=0)  # (n_layers+1, B, T, vocab_size)

    @torch.no_grad()
    def generate(
        self,
        bos_id: int,
        eos_id: int,
        max_new_tokens: int = 256,
        temperature: float = 1.0,
        top_p: float = 0.9,
        device: str = "cpu",
    ) -> list[int]:
        """
        Autoregressively generate a single token sequence starting from BOS.
        Stops at EOS or max_new_tokens.  Returns the full sequence including
        BOS (and EOS if generated).
        """
        self.eval()
        ids: list[int] = [bos_id]

        for _ in range(max_new_tokens):
            # Truncate context to max_seq_len if needed
            ctx = ids[-self.max_seq_len :]
            ctx_tensor = torch.tensor([ctx], dtype=torch.long, device=device)
            logits = self(ctx_tensor)[0, -1]  # (vocab_size,)

            # Temperature scaling
            if temperature != 1.0:
                logits = logits / temperature

            # Nucleus (top-p) sampling
            probs = torch.softmax(logits, dim=-1)
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative = torch.cumsum(sorted_probs, dim=0)
            # Remove tokens whose cumulative probability exceeds top_p,
            # but always keep at least the top token
            remove_mask = (cumulative - sorted_probs) > top_p
            sorted_probs[remove_mask] = 0.0
            sorted_probs /= sorted_probs.sum()
            next_id = sorted_indices[torch.multinomial(sorted_probs, num_samples=1)].item()

            ids.append(next_id)
            if next_id == eos_id:
                break

        return ids

    def forward_partial(self, input_ids: torch.Tensor, n_layers: int) -> torch.Tensor:
        """Forward through only the first ``n_layers`` blocks (0 = embedding only).

        Used by generate_from_layer() to ablate layer depth at inference time.
        """
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        for block in self.blocks[:n_layers]:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate_from_layer(
        self,
        bos_id: int,
        eos_id: int,
        n_layers: int,
        max_new_tokens: int = 256,
        temperature: float = 1.0,
        top_p: float = 0.9,
        device: str = "cpu",
    ) -> list[int]:
        """Generate using only the first ``n_layers`` transformer blocks.

        Enables layer-ablation experiments: pass n_layers=0..N to measure how
        much each additional layer contributes to molecular quality.
        """
        self.eval()
        ids: list[int] = [bos_id]

        for _ in range(max_new_tokens):
            ctx = ids[-self.max_seq_len :]
            ctx_tensor = torch.tensor([ctx], dtype=torch.long, device=device)
            logits = self.forward_partial(ctx_tensor, n_layers)[0, -1]

            if temperature != 1.0:
                logits = logits / temperature

            probs = torch.softmax(logits, dim=-1)
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative = torch.cumsum(sorted_probs, dim=0)
            remove_mask = (cumulative - sorted_probs) > top_p
            sorted_probs[remove_mask] = 0.0
            sorted_probs /= sorted_probs.sum()
            next_id = sorted_indices[torch.multinomial(sorted_probs, num_samples=1)].item()

            ids.append(next_id)
            if next_id == eos_id:
                break

        return ids
