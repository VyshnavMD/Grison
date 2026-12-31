"""Deterministic validation/test evaluator implementing ROADMAP.md's BPB contract.

Rules enforced:
- Runs under model.eval() and torch.inference_mode(), then restores prior training mode.
- Verifies tokenizer SHA-256 against manifest.json when check_tokenizer=True.
- Scores each source independently starting with an <|eos|> context token to predict
  the source's first token; carries the preceding token across chunks.
- Scores every original token target in the split exactly once (including the tail).
- Text BPB excludes inserted <|eos|> targets; EOS loss is tracked separately.
- Transfers a single [B, T+1] tensor per batch and accumulates losses/counts on-device
  to minimize host-device synchronization.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from artifacts import resolve_tokenizer_path, verify_tokenizer_file


def evaluate_bpb(
    model: torch.nn.Module,
    data_dir: Path,
    split: str = "val",
    batch_size: int = 16,
    device: str = "cuda",
    precision: str = "fp32",
    check_tokenizer: bool = True,
) -> dict:
    t0 = time.perf_counter()
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    split_meta = manifest["splits"][split]
    eos_id = int(manifest["eos_id"])
    vocab_size = int(manifest["vocab_size"])
    block_size = int(model.config.block_size)

    if check_tokenizer:
        tok_path = resolve_tokenizer_path(manifest["tokenizer"])
        verify_tokenizer_file(
            tok_path,
            expected_sha256=manifest["tokenizer_sha256"],
            expected_vocab_size=vocab_size,
            expected_special_ids={"<|eos|>": eos_id},
        )

    mm = np.memmap(data_dir / f"{split}.bin", dtype=np.uint16, mode="r")
    if len(mm) != split_meta["tokens"]:
        raise ValueError(f"{split}.bin length mismatch: expected {split_meta['tokens']}, got {len(mm)}")

    was_training = model.training
    model.eval()
    use_bf16 = (precision == "bf16" and device == "cuda" and torch.cuda.is_bf16_supported())

    per_source = {}
    total_text_nll = 0.0
    total_text_targets = 0
    total_eos_nll = 0.0
    total_eos_targets = 0
    total_utf8_bytes = 0

    try:
        with torch.inference_mode():
            for source_name, sm in split_meta["by_source"].items():
                start = int(sm["token_offset_start"])
                end = int(sm["token_offset_end"])
                src_bytes = int(sm["utf8_bytes"])
                src_docs = int(sm["docs"])

                # Build [eos_id, *src_tokens] once as uint16/int64 without duplicating chunks.
                n_src = end - start
                seq = np.empty(n_src + 1, dtype=np.int64)
                seq[0] = eos_id
                seq[1:] = mm[start:end]

                n_full = n_src // block_size
                tail_len = n_src % block_size

                # Keep all accumulators on-device; transfer once per source.
                src_text_nll_t = torch.zeros((), dtype=torch.float64, device=device)
                src_text_cnt_t = torch.zeros((), dtype=torch.long, device=device)
                src_eos_nll_t = torch.zeros((), dtype=torch.float64, device=device)
                src_eos_cnt_t = torch.zeros((), dtype=torch.long, device=device)

                def score_batch(batch_np: np.ndarray):
                    nonlocal src_text_nll_t, src_text_cnt_t, src_eos_nll_t, src_eos_cnt_t
                    t_batch = torch.from_numpy(batch_np).to(device, non_blocking=True)
                    xb = t_batch[:, :-1]
                    yb = t_batch[:, 1:]
                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            logits, _ = model(xb)
                    else:
                        logits, _ = model(xb)
                    losses = F.cross_entropy(
                        logits.float().reshape(-1, logits.size(-1)),
                        yb.reshape(-1),
                        reduction="none",
                    )
                    flat_y = yb.reshape(-1)
                    eos_mask = flat_y == eos_id
                    text_mask = ~eos_mask

                    src_text_nll_t += losses[text_mask].double().sum()
                    src_text_cnt_t += text_mask.sum()
                    src_eos_nll_t += losses[eos_mask].double().sum()
                    src_eos_cnt_t += eos_mask.sum()

                if n_full > 0:
                    # Vectorized stride trick view: row i is seq[i*T : i*T + T + 1] (zero copy).
                    itemsize = seq.strides[0]
                    full_view = np.lib.stride_tricks.as_strided(
                        seq,
                        shape=(n_full, block_size + 1),
                        strides=(block_size * itemsize, itemsize),
                    )
                    for b0 in range(0, n_full, batch_size):
                        batch_np = np.ascontiguousarray(full_view[b0 : b0 + batch_size])
                        score_batch(batch_np)

                if tail_len > 0:
                    tail_np = seq[n_full * block_size : n_full * block_size + tail_len + 1][None, :]
                    score_batch(np.ascontiguousarray(tail_np))

                src_text_nll = float(src_text_nll_t.item())
                src_text_targets = int(src_text_cnt_t.item())
                src_eos_nll = float(src_eos_nll_t.item())
                src_eos_targets = int(src_eos_cnt_t.item())

                if src_eos_targets != src_docs:
                    raise ValueError(
                        f"{source_name}: expected {src_docs} EOS targets, scored {src_eos_targets}"
                    )
                if src_text_targets + src_eos_targets != n_src:
                    raise ValueError(f"{source_name}: target count mismatch!")

                src_bpb = src_text_nll / (math.log(2.0) * src_bytes)
                src_eos_loss = src_eos_nll / max(src_eos_targets, 1)
                per_source[source_name] = {
                    "bpb": src_bpb,
                    "text_nll": src_text_nll,
                    "text_targets": src_text_targets,
                    "eos_loss": src_eos_loss,
                    "eos_targets": src_eos_targets,
                    "utf8_bytes": src_bytes,
                }

                total_text_nll += src_text_nll
                total_text_targets += src_text_targets
                total_eos_nll += src_eos_nll
                total_eos_targets += src_eos_targets
                total_utf8_bytes += src_bytes
    finally:
        model.train(was_training)

    expected_text_targets = split_meta["tokens"] - split_meta["docs"]
    if total_text_targets != expected_text_targets:
        raise ValueError(
            f"Expected {expected_text_targets} text targets, scored {total_text_targets}"
        )
    if total_utf8_bytes != split_meta["utf8_bytes"]:
        raise ValueError("UTF-8 byte denominator mismatch!")

    overall_bpb = total_text_nll / (math.log(2.0) * total_utf8_bytes)
    overall_eos_loss = total_eos_nll / max(total_eos_targets, 1)
    text_loss_nats = total_text_nll / total_text_targets
    uniform_bpb = (math.log(vocab_size) * total_text_targets) / (math.log(2.0) * total_utf8_bytes)

    return {
        "split": split,
        "bpb": overall_bpb,
        "uniform_bpb": uniform_bpb,
        "text_loss_nats": text_loss_nats,
        "ppl_text": math.exp(min(text_loss_nats, 20.0)),
        "text_nll": total_text_nll,
        "text_targets": total_text_targets,
        "eos_loss": overall_eos_loss,
        "eos_targets": total_eos_targets,
        "utf8_bytes": total_utf8_bytes,
        "eval_seconds": time.perf_counter() - t0,
        "per_source": per_source,
    }


def evaluate_bpb_doc_reset(
    model: torch.nn.Module,
    data_dir: Path,
    split: str = "val",
    batch_size: int = 8,
    device: str = "cuda",
    precision: str = "fp32",
    check_tokenizer: bool = True,
) -> dict:
    """EOS-prefixed document-reset BPB evaluator (zero cross-document attention leakage).

    Every EOS-terminated document is prefixed with `<|eos|>` so its first token is scored
    just like the packed evaluator, matching exact text/EOS target counts without allowing
    adjacent-document template shortcuts (e.g. mirrored counterfactual pairs). Long docs
    are split into non-overlapping `block_size`-target segments with fresh context reset.
    """
    t0 = time.perf_counter()
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    split_meta = manifest["splits"][split]
    eos_id = int(manifest["eos_id"])
    vocab_size = int(manifest["vocab_size"])
    block_size = int(model.config.block_size)

    if check_tokenizer:
        tok_path = resolve_tokenizer_path(manifest["tokenizer"])
        verify_tokenizer_file(
            tok_path,
            expected_sha256=manifest["tokenizer_sha256"],
            expected_vocab_size=vocab_size,
            expected_special_ids={"<|eos|>": eos_id},
        )

    mm = np.memmap(data_dir / f"{split}.bin", dtype=np.uint16, mode="r")
    if len(mm) != split_meta["tokens"]:
        raise ValueError(f"{split}.bin length mismatch: expected {split_meta['tokens']}, got {len(mm)}")

    was_training = model.training
    model.eval()
    use_bf16 = (precision == "bf16" and device == "cuda" and torch.cuda.is_bf16_supported())

    per_source = {}
    total_text_nll = 0.0
    total_text_targets = 0
    total_eos_nll = 0.0
    total_eos_targets = 0
    total_utf8_bytes = 0

    try:
        with torch.inference_mode():
            for source_name, sm in split_meta["by_source"].items():
                start = int(sm["token_offset_start"])
                end = int(sm["token_offset_end"])
                src_bytes = int(sm["utf8_bytes"])
                src_docs = int(sm["docs"])
                seg_all = mm[start:end]
                eos_pos = np.flatnonzero(seg_all == eos_id)
                if len(eos_pos) != src_docs:
                    raise ValueError(
                        f"{source_name}: expected {src_docs} EOS markers in slice, found {len(eos_pos)}"
                    )

                chunks: list[np.ndarray] = []
                prev = 0
                for ep in eos_pos:
                    doc = seg_all[prev : ep + 1]
                    prev = int(ep) + 1
                    if doc.size == 0:
                        continue
                    full = np.empty(doc.size + 1, dtype=np.int64)
                    full[0] = eos_id
                    full[1:] = doc
                    pos = 0
                    while pos < full.size - 1:
                        cend = min(full.size, pos + block_size + 1)
                        ch = full[pos:cend]
                        if ch.size >= 2:
                            chunks.append(ch)
                        if cend == full.size:
                            break
                        pos += block_size

                chunks.sort(key=len)
                src_text_nll_t = torch.zeros((), dtype=torch.float64, device=device)
                src_text_cnt_t = torch.zeros((), dtype=torch.long, device=device)
                src_eos_nll_t = torch.zeros((), dtype=torch.float64, device=device)
                src_eos_cnt_t = torch.zeros((), dtype=torch.long, device=device)

                for b0 in range(0, len(chunks), batch_size):
                    batch = chunks[b0 : b0 + batch_size]
                    mlen = max(len(c) for c in batch)
                    inp_np = np.zeros((len(batch), mlen - 1), dtype=np.int64)
                    tgt_np = np.full((len(batch), mlen - 1), -100, dtype=np.int64)
                    for r, c in enumerate(batch):
                        L = len(c) - 1
                        inp_np[r, :L] = c[:L]
                        tgt_np[r, :L] = c[1:]
                    xb = torch.from_numpy(inp_np).to(device, non_blocking=True)
                    yb = torch.from_numpy(tgt_np).to(device, non_blocking=True)
                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            logits, _ = model(xb)
                    else:
                        logits, _ = model(xb)
                    losses = F.cross_entropy(
                        logits.float().reshape(-1, logits.size(-1)),
                        yb.reshape(-1),
                        ignore_index=-100,
                        reduction="none",
                    )
                    flat_y = yb.reshape(-1)
                    valid = flat_y != -100
                    eos_mask = valid & (flat_y == eos_id)
                    text_mask = valid & (flat_y != eos_id)

                    src_text_nll_t += losses[text_mask].double().sum()
                    src_text_cnt_t += text_mask.sum()
                    src_eos_nll_t += losses[eos_mask].double().sum()
                    src_eos_cnt_t += eos_mask.sum()

                src_text_nll = float(src_text_nll_t.item())
                src_text_targets = int(src_text_cnt_t.item())
                src_eos_nll = float(src_eos_nll_t.item())
                src_eos_targets = int(src_eos_cnt_t.item())
                if src_eos_targets != src_docs:
                    raise ValueError(
                        f"{source_name} (doc_reset): expected {src_docs} EOS targets, scored {src_eos_targets}"
                    )
                if src_text_targets + src_eos_targets != (end - start):
                    raise ValueError(f"{source_name} (doc_reset): target count mismatch!")

                per_source[source_name] = {
                    "bpb": src_text_nll / (math.log(2.0) * src_bytes),
                    "text_nll": src_text_nll,
                    "text_targets": src_text_targets,
                    "eos_loss": src_eos_nll / max(src_eos_targets, 1),
                    "eos_targets": src_eos_targets,
                    "utf8_bytes": src_bytes,
                }
                total_text_nll += src_text_nll
                total_text_targets += src_text_targets
                total_eos_nll += src_eos_nll
                total_eos_targets += src_eos_targets
                total_utf8_bytes += src_bytes
    finally:
        model.train(was_training)

    expected_text_targets = split_meta["tokens"] - split_meta["docs"]
    if total_text_targets != expected_text_targets:
        raise ValueError(
            f"doc_reset: expected {expected_text_targets} text targets, scored {total_text_targets}"
        )
    if total_utf8_bytes != split_meta["utf8_bytes"]:
        raise ValueError("doc_reset: UTF-8 byte denominator mismatch!")

    overall_bpb = total_text_nll / (math.log(2.0) * total_utf8_bytes)
    overall_eos_loss = total_eos_nll / max(total_eos_targets, 1)
    text_loss_nats = total_text_nll / total_text_targets
    uniform_bpb = (math.log(vocab_size) * total_text_targets) / (math.log(2.0) * total_utf8_bytes)

    return {
        "split": split,
        "mode": "doc_reset_eos_prefixed",
        "bpb": overall_bpb,
        "uniform_bpb": uniform_bpb,
        "text_loss_nats": text_loss_nats,
        "ppl_text": math.exp(min(text_loss_nats, 20.0)),
        "text_nll": total_text_nll,
        "text_targets": total_text_targets,
        "eos_loss": overall_eos_loss,
        "eos_targets": total_eos_targets,
        "utf8_bytes": total_utf8_bytes,
        "eval_seconds": time.perf_counter() - t0,
        "per_source": per_source,
    }


def format_eval_summary(res: dict) -> str:
    src_str = " | ".join(
        f"{name}: {info['bpb']:.4f}" for name, info in res["per_source"].items()
    )
    return (
        f"[{res['split']}] BPB={res['bpb']:.4f} (unif={res['uniform_bpb']:.4f}) | "
        f"nats/tok={res['text_loss_nats']:.4f} | eos={res['eos_loss']:.4f} | "
        f"eval={res.get('eval_seconds', 0.0):.2f}s | {src_str}"
    )
