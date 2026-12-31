"""Export a Grison V2 PyTorch inference checkpoint (.pt) to GGUF v3 (F32).

Targets Nyrak (and standard GGML/llama.cpp loaders) with zero external
dependencies beyond PyTorch + NumPy + stdlib.

Notes:
- Grison V2 uses split-half (NeoX) RoPE, RMSNorm, SwiGLU, GQA, tied embeddings.
- Setting ``general.architecture = "smollm"`` tells Nyrak to auto-select
  ``RopeMode::NeoX`` even when ``--rope neox`` is omitted.
- Fused ``qkv_proj`` and ``w_gate_up`` are split into standard separate
  ``attn_q/k/v`` and ``ffn_gate/up`` tensors for broad GGUF compatibility.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GRISON_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}<|user|>{{ message['content'] }}"
    "{% elif message['role'] == 'assistant' %}<|assistant|>{{ message['content'] }}<|eos|>"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)

# GGML tensor type
GGML_TYPE_F32 = 0


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(key: str, vtype: int, value: Any) -> bytes:
    out = bytearray(_pack_str(key))
    out += struct.pack("<I", vtype)
    if vtype == GGUF_TYPE_UINT32:
        out += struct.pack("<I", int(value))
    elif vtype == GGUF_TYPE_FLOAT32:
        out += struct.pack("<f", float(value))
    elif vtype == GGUF_TYPE_BOOL:
        out += struct.pack("<B", 1 if value else 0)
    elif vtype == GGUF_TYPE_STRING:
        out += _pack_str(str(value))
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type, items = value
        out += struct.pack("<IQ", elem_type, len(items))
        if elem_type == GGUF_TYPE_STRING:
            for item in items:
                out += _pack_str(str(item))
        elif elem_type == GGUF_TYPE_INT32:
            for item in items:
                out += struct.pack("<i", int(item))
        else:
            raise ValueError(f"Unsupported array element type: {elem_type}")
    else:
        raise ValueError(f"Unsupported metadata value type: {vtype}")
    return bytes(out)


def _align_up(offset: int, alignment: int = DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _load_tokenizer_meta(tok_path: Path, expected_vocab_size: int) -> tuple[list[str], list[str], int]:
    tok = json.loads(tok_path.read_text(encoding="utf-8"))
    model = tok["model"]
    if model.get("type") != "BPE":
        raise ValueError(f"Expected BPE tokenizer, got {model.get('type')!r}")

    vocab_map: dict[str, int] = model["vocab"]
    tokens = [""] * expected_vocab_size
    for piece, idx in vocab_map.items():
        if not (0 <= idx < expected_vocab_size):
            raise ValueError(f"Token id out of range: {piece!r} -> {idx}")
        tokens[idx] = piece

    for at in tok.get("added_tokens", []):
        idx = int(at["id"])
        if 0 <= idx < expected_vocab_size:
            tokens[idx] = str(at["content"])

    if any(t == "" for t in tokens):
        missing = [i for i, t in enumerate(tokens) if t == ""][:5]
        raise ValueError(f"Tokenizer vocab has empty slots at ids: {missing}")

    merges_raw = model.get("merges", [])
    merges: list[str] = []
    for entry in merges_raw:
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            a, b = str(entry[0]), str(entry[1])
        elif isinstance(entry, str):
            a, b = entry.split(" ", 1)
        else:
            raise ValueError(f"Unexpected merge entry: {entry!r}")
        if " " in a:
            raise ValueError(f"Merge left side contains space (breaks GGUF split_once): {a!r}")
        merges.append(f"{a} {b}")

    pad_id = 0
    eos_id = 1
    for at in tok.get("added_tokens", []):
        if at.get("content") == "<|pad|>":
            pad_id = int(at["id"])
        elif at.get("content") == "<|eos|>":
            eos_id = int(at["id"])

    return tokens, merges, eos_id, pad_id


def _build_tensors(sd: dict[str, torch.Tensor], cfg: dict[str, Any]) -> list[tuple[str, np.ndarray]]:
    n_layer = int(cfg["n_layer"])
    n_embd = int(cfg["n_embd"])
    n_head = int(cfg["n_head"])
    n_kv_head = int(cfg["n_kv_head"])
    head_dim = n_embd // n_head
    q_dim = n_head * head_dim
    kv_dim = n_kv_head * head_dim
    inter = int(cfg["intermediate_size"])

    emb = sd["token_emb.weight"].detach().to(dtype=torch.float32, device="cpu").contiguous()
    if "lm_head.weight" in sd:
        lm_head = sd["lm_head.weight"].detach().to(dtype=torch.float32, device="cpu").contiguous()
        tied = torch.equal(emb, lm_head)
    else:
        tied = True

    tensors: list[tuple[str, np.ndarray]] = [("token_embd.weight", emb.numpy())]
    if not tied:
        tensors.append(("output.weight", lm_head.numpy()))

    norm_f = sd["norm_f.weight"].detach().to(dtype=torch.float32, device="cpu").contiguous().numpy()
    tensors.append(("output_norm.weight", norm_f))

    for i in range(n_layer):
        p = f"blocks.{i}."
        attn_norm = sd[p + "attn_norm.weight"].detach().to(torch.float32).cpu().contiguous().numpy()
        ffn_norm = sd[p + "ffn_norm.weight"].detach().to(torch.float32).cpu().contiguous().numpy()

        qkv = sd[p + "attn.qkv_proj.weight"].detach().to(torch.float32).cpu().contiguous()
        q, k, v = torch.split(qkv, (q_dim, kv_dim, kv_dim), dim=0)
        wo = sd[p + "attn.o_proj.weight"].detach().to(torch.float32).cpu().contiguous()

        if p + "mlp.w_gate_up.weight" in sd:
            gate_up = sd[p + "mlp.w_gate_up.weight"].detach().to(torch.float32).cpu().contiguous()
            gate, up = torch.split(gate_up, (inter, inter), dim=0)
        else:
            gate = sd[p + "mlp.w_gate.weight"].detach().to(torch.float32).cpu().contiguous()
            up = sd[p + "mlp.w_up.weight"].detach().to(torch.float32).cpu().contiguous()
        down = sd[p + "mlp.w_down.weight"].detach().to(torch.float32).cpu().contiguous()

        tensors.extend([
            (f"blk.{i}.attn_norm.weight", attn_norm),
            (f"blk.{i}.attn_q.weight", q.contiguous().numpy()),
            (f"blk.{i}.attn_k.weight", k.contiguous().numpy()),
            (f"blk.{i}.attn_v.weight", v.contiguous().numpy()),
            (f"blk.{i}.attn_output.weight", wo.numpy()),
            (f"blk.{i}.ffn_norm.weight", ffn_norm),
            (f"blk.{i}.ffn_gate.weight", gate.contiguous().numpy()),
            (f"blk.{i}.ffn_up.weight", up.contiguous().numpy()),
            (f"blk.{i}.ffn_down.weight", down.numpy()),
        ])

    for name, arr in tensors:
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in tensor {name}")
    return tensors


def export_checkpoint(
    ckpt_path: Path,
    tokenizer_path: Path,
    out_path: Path,
    *,
    arch: str = "smollm",
    model_name: str | None = None,
) -> dict[str, Any]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    if cfg.get("architecture") != "grison_v2":
        raise ValueError(f"Only grison_v2 is supported, got {cfg.get('architecture')!r}")

    vocab_size = int(cfg["vocab_size"])
    tokens, merges, eos_id, pad_id = _load_tokenizer_meta(tokenizer_path, vocab_size)
    token_types = [
        3 if t in ("<|pad|>", "<|eos|>", "<|user|>", "<|assistant|>") else 1
        for t in tokens
    ]
    tensors = _build_tensors(ck["model"], cfg)

    metadata: list[tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, arch),
        ("general.name", GGUF_TYPE_STRING, model_name or ckpt_path.stem),
        ("general.alignment", GGUF_TYPE_UINT32, DEFAULT_ALIGNMENT),
        (f"{arch}.context_length", GGUF_TYPE_UINT32, int(cfg["block_size"])),
        (f"{arch}.embedding_length", GGUF_TYPE_UINT32, int(cfg["n_embd"])),
        (f"{arch}.block_count", GGUF_TYPE_UINT32, int(cfg["n_layer"])),
        (f"{arch}.feed_forward_length", GGUF_TYPE_UINT32, int(cfg["intermediate_size"])),
        (f"{arch}.attention.head_count", GGUF_TYPE_UINT32, int(cfg["n_head"])),
        (f"{arch}.attention.head_count_kv", GGUF_TYPE_UINT32, int(cfg["n_kv_head"])),
        (f"{arch}.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, float(cfg["rmsnorm_eps"])),
        (f"{arch}.rope.freq_base", GGUF_TYPE_FLOAT32, float(cfg["rope_theta"])),
        (f"{arch}.vocab_size", GGUF_TYPE_UINT32, vocab_size),
        ("tokenizer.ggml.model", GGUF_TYPE_STRING, "gpt2"),
        ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, tokens)),
        ("tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, token_types)),
        ("tokenizer.ggml.merges", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, merges)),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, eos_id),
        ("tokenizer.ggml.padding_token_id", GGUF_TYPE_UINT32, pad_id),
        ("tokenizer.ggml.add_bos_token", GGUF_TYPE_BOOL, False),
        ("tokenizer.chat_template", GGUF_TYPE_STRING, GRISON_CHAT_TEMPLATE),
    ]

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(metadata))
    for k, vt, v in metadata:
        header += _pack_kv(k, vt, v)

    tensor_infos = bytearray()
    data_offset = 0
    tensor_bytes_list: list[tuple[int, bytes]] = []
    for name, arr in tensors:
        arr_f32 = np.ascontiguousarray(arr, dtype="<f4")
        # GGUF dimensions are reversed from PyTorch/NumPy row-major shape: [ne0, ne1, ...]
        dims = tuple(reversed(arr_f32.shape))
        aligned_offset = _align_up(data_offset, DEFAULT_ALIGNMENT)
        tensor_infos += _pack_str(name)
        tensor_infos += struct.pack("<I", len(dims))
        for d in dims:
            tensor_infos += struct.pack("<Q", int(d))
        tensor_infos += struct.pack("<IQ", GGML_TYPE_F32, aligned_offset)
        raw = arr_f32.tobytes()
        tensor_bytes_list.append((aligned_offset, raw))
        data_offset = aligned_offset + len(raw)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(header)
        f.write(tensor_infos)
        pos = len(header) + len(tensor_infos)
        data_start = _align_up(pos, DEFAULT_ALIGNMENT)
        if data_start > pos:
            f.write(b"\x00" * (data_start - pos))
        written = 0
        for rel_offset, raw in tensor_bytes_list:
            if rel_offset > written:
                f.write(b"\x00" * (rel_offset - written))
                written = rel_offset
            f.write(raw)
            written += len(raw)
    tmp_path.replace(out_path)

    return {
        "out_path": str(out_path),
        "bytes": out_path.stat().st_size,
        "arch": arch,
        "step": ck.get("step"),
        "tensors": len(tensors),
        "vocab_size": vocab_size,
        "merges": len(merges),
        "eos_id": eos_id,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Export Grison V2 .pt checkpoint to GGUF v3 (F32).")
    p.add_argument("--ckpt", required=True, type=Path, help="Input .pt checkpoint path")
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("data/english_v2/tokenizers/bpe_v2_16k.json"),
        help="Path to HuggingFace BPE tokenizer JSON",
    )
    p.add_argument("--out", required=True, type=Path, help="Output .gguf path")
    p.add_argument(
        "--arch",
        default="smollm",
        choices=("smollm", "llama"),
        help="GGUF general.architecture (default: smollm -> NeoX RoPE in Nyrak)",
    )
    p.add_argument("--name", default=None, help="Optional general.name metadata")
    args = p.parse_args()

    info = export_checkpoint(args.ckpt, args.tokenizer, args.out, arch=args.arch, model_name=args.name)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
