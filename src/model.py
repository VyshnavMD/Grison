from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 16384
    block_size: int = 512   # maximum context length (how many tokens the model sees at once)
    n_layer: int = 12       # number of stacked Transformer blocks
    n_head: int = 8         # number of parallel attention heads per block
    n_embd: int = 512       # width of each token's vector representation
    dropout: float = 0.1
    use_sdpa: bool = False  # optional PyTorch Flash/SDPA attention (Stage 6F benchmark)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention.

    Lets each token look back at earlier tokens (never future tokens!)
    and gather relevant context.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"

        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.dropout_p = config.dropout
        self.use_sdpa = config.use_sdpa

        # Single linear layer that produces Queries (Q), Keys (K), and Values (V) together
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        # Projects the combined attention heads back to n_embd
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Lower-triangular mask only needed for manual attention path
        if not self.use_sdpa:
            mask = torch.tril(torch.ones(config.block_size, config.block_size))
            self.register_buffer("bias", mask.view(1, 1, config.block_size, config.block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch size, sequence length, n_embd

        # 1. Project input into Q, K, V and split into (B, n_head, T, head_dim)
        qkv = self.c_attn(x)
        q, k, v = qkv.split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if self.use_sdpa:
            # PyTorch native Flash/Mem-efficient/Math SDPA (disables dropout in eval mode)
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=True,
            )
        else:
            # 2. Attention scores: how strongly each token matches every earlier token
            #    Scaled by 1 / sqrt(head_dim) so softmax doesn't saturate
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))

            # 3. Causal mask: set future positions to -infinity so softmax turns them into 0.0
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)

            # 4. Weighted mix of Values (V)
            y = att @ v  # (B, n_head, T, head_dim)

        # 5. Stitch all heads back together into (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """Feed-forward network applied independently to each token after attention.

    Attention mixes information BETWEEN tokens; MLP processes each token deeply.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return self.dropout(x)


class TransformerBlock(nn.Module):
    """One decoder block: Pre-Norm Attention + Pre-Norm MLP, both with residual shortcuts."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """Scalable decoder-only Transformer (from ~0.5M debug models up to 50M+ SLMs)."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: share token embedding weights with output projection
        # Saves vocab_size * n_embd parameters (huge win at 50M!)
        self.token_emb.weight = self.lm_head.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        last_token_only: bool = False,
    ):
        B, T = idx.shape
        assert T <= self.config.block_size, f"Sequence length {T} exceeds block_size {self.config.block_size}"

        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.drop(self.token_emb(idx) + self.pos_emb(pos))

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        if last_token_only and targets is None:
            logits = self.lm_head(x[:, -1:, :])  # (B, 1, vocab_size) for fast decoding
            return logits, None

        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0) -> torch.Tensor:
        for _ in range(max_new_tokens):
            # Crop context to the last block_size tokens if it gets too long
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    # 1. Tiny debug config -> fast local testing on RTX 3050
    mini_cfg = GPTConfig(vocab_size=64, block_size=64, n_layer=4, n_head=4, n_embd=128, dropout=0.1)
    mini_model = GPT(mini_cfg).to(device)

    x = torch.randint(0, mini_cfg.vocab_size, (2, 16), device=device)
    y = torch.randint(0, mini_cfg.vocab_size, (2, 16), device=device)
    logits, loss = mini_model(x, y)
    generated = mini_model.generate(x[:1, :4], max_new_tokens=8)

    print(f"[MINI on {device}] Params: {mini_model.count_parameters():,}")
    print(f"  Logits shape: {logits.shape}")
    print(f"  Initial loss: {loss.item():.4f}  (expected ~ln(64) = {math.log(64):.4f})")
    print(f"  Generated shape: {generated.shape}")

    # 2. Target ~50M config (checked on CPU to avoid unnecessary VRAM usage)
    target_cfg = GPTConfig(vocab_size=16384, block_size=512, n_layer=12, n_head=8, n_embd=512, dropout=0.1)
    target_model = GPT(target_cfg)
    print(f"\n[TARGET 50M-class] Params: {target_model.count_parameters():,}")
    print(f"  vocab={target_cfg.vocab_size}, ctx={target_cfg.block_size}, "
          f"layers={target_cfg.n_layer}, heads={target_cfg.n_head}, embd={target_cfg.n_embd}")
