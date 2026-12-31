"""Grison V2 decoder-only Transformer (Llama-style modern baseline).

Components:
- Pre-RMSNorm (FP32 variance accumulation, output cast back to input dtype)
- Rotary Position Embeddings (RoPE, split-half / rotate_half pairing, explicit pos_offset)
- Configurable MHA / GQA (n_head % n_kv_head == 0) with compact QKV projection
- Explicit KV repeat_interleave expansion path (default) vs native enable_gqa=True
- SwiGLU feed-forward network (fused gate_up or separate gate/up projections)
- Bias-free linear projections, tied token embedding / lm_head, optional dropout
- Full backward isolation from src/model.py (GPT V1 / EXP-004 through EXP-018)
"""

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GrisonV2Config:
    architecture: str = "grison_v2"
    vocab_size: int = 16384
    block_size: int = 512
    n_layer: int = 10
    n_head: int = 9
    n_kv_head: int = 9
    n_embd: int = 576
    intermediate_size: int = 1536
    rmsnorm_eps: float = 1e-5
    rope_theta: float = 10000.0
    dropout: float = 0.0
    use_sdpa: bool = True
    swiglu_fused: bool = True
    gqa_mode: str = "expand"  # "expand" (fast on PyTorch/CUDA without Flash) or "native"

    def __post_init__(self):
        if self.architecture != "grison_v2":
            raise ValueError(f"Expected architecture='grison_v2', got {self.architecture!r}")
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")
        head_dim = self.n_embd // self.n_head
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
        if self.n_kv_head <= 0 or self.n_head % self.n_kv_head != 0:
            raise ValueError(f"n_head ({self.n_head}) must be divisible by positive n_kv_head ({self.n_kv_head})")
        if self.gqa_mode not in ("expand", "native"):
            raise ValueError(f"Unsupported gqa_mode={self.gqa_mode!r}; expected 'expand' or 'native'")
        if self.intermediate_size <= 0:
            raise ValueError(f"intermediate_size must be > 0, got {self.intermediate_size}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")


def analytical_v2_params(cfg: GrisonV2Config) -> int:
    """Exact closed-form parameter count for GrisonV2 (tied embeddings, bias-free)."""
    head_dim = cfg.n_embd // cfg.n_head
    kv_dim = cfg.n_kv_head * head_dim
    emb = cfg.vocab_size * cfg.n_embd
    per_layer = (
        cfg.n_embd  # attn_norm
        + cfg.n_embd * (cfg.n_embd + 2 * kv_dim)  # qkv
        + cfg.n_embd * cfg.n_embd  # o_proj
        + cfg.n_embd  # ffn_norm
        + 3 * cfg.n_embd * cfg.intermediate_size  # swiglu
    )
    final_norm = cfg.n_embd
    return emb + cfg.n_layer * per_layer + final_norm


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization using fused CUDA F.rms_norm when available.

    Casts weight to input dtype before calling F.rms_norm so PyTorch dispatches to the
    fused kernel (otherwise BF16 x + FP32 weight falls back to a ~5.8x slower unfused path).
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), weight=self.weight.to(dtype=x.dtype), eps=self.eps)


def precompute_rope_cache(
    block_size: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute split-half RoPE cos/sin tables of shape (1, 1, block_size, head_dim // 2)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / float(head_dim)))
    positions = torch.arange(block_size, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, inv_freq)  # (block_size, head_dim // 2)
    cos = freqs.cos().view(1, 1, block_size, head_dim // 2)
    sin = freqs.sin().view(1, 1, block_size, head_dim // 2)
    return cos, sin


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply split-half (rotate_half) RoPE to x of shape (B, H, T, head_dim).

    Pairs dimension i with dimension i + head_dim // 2:
        out[i]     = x[i] * cos[i] - x[i + d/2] * sin[i]
        out[i+d/2] = x[i+d/2] * cos[i] + x[i] * sin[i]
    """
    d_half = x.shape[-1] // 2
    x1 = x[..., :d_half]
    x2 = x[..., d_half:]
    cos_t = cos if (cos.dtype == x.dtype and cos.device == x.device) else cos.to(dtype=x.dtype, device=x.device)
    sin_t = sin if (sin.dtype == x.dtype and sin.device == x.device) else sin.to(dtype=x.dtype, device=x.device)
    out1 = x1 * cos_t - x2 * sin_t
    out2 = x2 * cos_t + x1 * sin_t
    return torch.cat((out1, out2), dim=-1)


class V2CausalSelfAttention(nn.Module):
    """Causal multi-head / grouped-query self-attention with RoPE and compact QKV."""

    def __init__(self, config: GrisonV2Config):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_rep = config.n_head // config.n_kv_head
        self.head_dim = config.n_embd // config.n_head
        self.q_dim = self.n_head * self.head_dim
        self.kv_dim = self.n_kv_head * self.head_dim
        self.dropout_p = config.dropout
        self.use_sdpa = config.use_sdpa
        self.gqa_mode = config.gqa_mode
        self.block_size = config.block_size

        # Combined compact QKV projection: n_embd -> q_dim + 2 * kv_dim
        self.qkv_proj = nn.Linear(config.n_embd, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, config.n_embd, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        self.resid_dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()

        if not self.use_sdpa:
            mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
            self.register_buffer("causal_mask", mask.view(1, 1, config.block_size, config.block_size), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        B, T, C = x.shape

        qkv = self.qkv_proj(x)
        q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        q = apply_rotary_emb(q, rope_cos, rope_sin)
        k = apply_rotary_emb(k, rope_cos, rope_sin)

        drop_p = self.dropout_p if self.training else 0.0
        if self.use_sdpa:
            if self.n_rep > 1 and self.gqa_mode == "native":
                y = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=None,
                    dropout_p=drop_p,
                    is_causal=True,
                    enable_gqa=True,
                )
            else:
                if self.n_rep > 1:
                    k = k.repeat_interleave(self.n_rep, dim=1)
                    v = v.repeat_interleave(self.n_rep, dim=1)
                y = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=None,
                    dropout_p=drop_p,
                    is_causal=True,
                )
        else:
            if self.n_rep > 1:
                k = k.repeat_interleave(self.n_rep, dim=1)
                v = v.repeat_interleave(self.n_rep, dim=1)
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            att = att.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
            att = F.softmax(att.float(), dim=-1).to(dtype=q.dtype)
            att = self.attn_dropout(att)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.o_proj(y))


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network: down(SiLU(gate(x)) * up(x))."""

    def __init__(self, config: GrisonV2Config):
        super().__init__()
        self.fused = config.swiglu_fused
        if self.fused:
            self.w_gate_up = nn.Linear(config.n_embd, 2 * config.intermediate_size, bias=False)
        else:
            self.w_gate = nn.Linear(config.n_embd, config.intermediate_size, bias=False)
            self.w_up = nn.Linear(config.n_embd, config.intermediate_size, bias=False)
        self.w_down = nn.Linear(config.intermediate_size, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        else:
            gate = self.w_gate(x)
            up = self.w_up(x)
        return self.dropout(self.w_down(F.silu(gate) * up))


class V2TransformerBlock(nn.Module):
    """Pre-RMSNorm block: Attention (with RoPE) + SwiGLU MLP, residual shortcuts."""

    def __init__(self, config: GrisonV2Config):
        super().__init__()
        self.attn_norm = RMSNorm(config.n_embd, eps=config.rmsnorm_eps)
        self.attn = V2CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.n_embd, eps=config.rmsnorm_eps)
        self.mlp = SwiGLU(config)

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), rope_cos, rope_sin)
        x = x + self.mlp(self.ffn_norm(x))
        return x


class GrisonV2(nn.Module):
    """Modern decoder-only SLM architecture (RMSNorm + RoPE + GQA/MHA + SwiGLU)."""

    def __init__(self, config: GrisonV2Config):
        super().__init__()
        self.config = config
        self.head_dim = config.n_embd // config.n_head

        self.token_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        self.blocks = nn.ModuleList([V2TransformerBlock(config) for _ in range(config.n_layer)])
        self.norm_f = RMSNorm(config.n_embd, eps=config.rmsnorm_eps)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying
        self.token_emb.weight = self.lm_head.weight

        cos, sin = precompute_rope_cache(config.block_size, self.head_dim, theta=config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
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
        pos_offset: int = 0,
        bf16_resid: bool = False,
        loss_only: bool = False,
    ):
        B, T = idx.shape
        if pos_offset < 0 or pos_offset + T > self.config.block_size:
            raise ValueError(
                f"Positions [{pos_offset}, {pos_offset + T}) exceed block_size {self.config.block_size}"
            )

        x = self.drop(self.token_emb(idx))
        ac_cuda = x.is_cuda and torch.is_autocast_enabled("cuda")
        rope_dtype = torch.get_autocast_dtype("cuda") if ac_cuda else x.dtype
        if bf16_resid and ac_cuda:
            x = x.to(dtype=rope_dtype)
        rope_cos = self.rope_cos[:, :, pos_offset : pos_offset + T, :].to(dtype=rope_dtype)
        rope_sin = self.rope_sin[:, :, pos_offset : pos_offset + T, :].to(dtype=rope_dtype)
        for block in self.blocks:
            x = block(x, rope_cos, rope_sin)
        x = self.norm_f(x)

        if last_token_only and targets is None:
            logits = self.lm_head(x[:, -1:, :])
            return logits, None

        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            if loss_only:
                return None, loss
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond, last_token_only=True)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx
