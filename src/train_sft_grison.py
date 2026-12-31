"""Dedicated Stage 8 SFT trainer for Grison-50M (assistant-only loss, zero leakage).

Key guarantees:
- Separate from pretraining `train_grison_mini.py`; preserves base checkpoints untouched.
- Optional strict `--expected-sha256` & `--expected-step` base-checkpoint identity verification.
- Exact `<|user|>{q}<|assistant|>{a}<|eos|>` format matching chat inference.
- Single next-token shift ONLY: `x = toks[:, :-1]`, `y = toks[:, 1:]`, `m = mask[:, 1:]`.
- Assistant-only cross-entropy loss (including `<|eos|>`); user/role/pad targets = `-100`.
- Does NOT reinitialize role embeddings.
- Zero cross-example attention leakage (one padded conversation per row).
- Built-in `--mode verify` checks: masking gradient isolation, shift parity, tiny overfit.
- Exports & retains BOTH `*_best_infer.pt` and `*_last_infer.pt` ready for `src/export_gguf.py`.
- Evaluates frozen single-turn + multi-turn probes (`evals/grison_sft_probes.json`) on
  parent, best, and last checkpoints with EOS-stop & repetition telemetry.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from artifacts import (  # noqa: E402
    build_model,
    config_from_dict,
    export_inference_checkpoint,
    file_sha256,
    get_special_token_ids,
    load_inference_checkpoint,
    load_trusted_training_checkpoint,
    resolve_tokenizer_path,
    verify_tokenizer_file,
)

PROBES_REL = "evals/grison_sft_probes.json"
EXPECTED_SPECIAL_IDS = {"<|pad|>": 0, "<|eos|>": 1, "<|user|>": 2, "<|assistant|>": 3}


def _has_native_bf16() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 8  # Ampere+ (RTX 3050 SM 8.6 = True; T4 SM 7.5 = False -> FP16)


def _load_parent(ckpt_path: Path, device: str):
    p = Path(ckpt_path)
    try:
        ck, cfg, model = load_inference_checkpoint(p, device=device)
        meta = dict(ck.get("meta") or {})
        return cfg, model, meta, ck.get("step")
    except Exception:
        ck = load_trusted_training_checkpoint(p, device="cpu")
        cfg = config_from_dict(ck["config"])
        model = build_model(cfg).to(device)
        model.load_state_dict(ck["model"], strict=True)
        meta = dict(ck.get("meta") or {})
        return cfg, model, meta, ck.get("step")


def compute_sft_loss(logits: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Compute exact single-shifted assistant-only cross-entropy loss (`ignore_index=-100`)."""
    targets = tokens[:, 1:].contiguous()
    m = mask[:, 1:].contiguous()
    masked_targets = targets.masked_fill(m == 0, -100)
    n_valid = int((masked_targets != -100).sum().item())
    if n_valid == 0:
        return logits.sum() * 0.0, 0
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        masked_targets.reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )
    return loss, n_valid


def sft_forward_loss(
    model, tokens: torch.Tensor, mask: torch.Tensor, use_amp: bool, amp_dtype: torch.dtype
) -> tuple[torch.Tensor, int]:
    x = tokens[:, :-1].contiguous()
    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
        logits, _ = model(x)
    return compute_sft_loss(logits.float(), tokens, mask)


def _fourgram_rep(text: str) -> float:
    words = text.lower().split()
    if len(words) < 4:
        return 0.0
    grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    return 1.0 - (len(set(grams)) / len(grams))


@torch.inference_mode()
def generate_chat_from_ids(
    model,
    tok,
    sids: dict[str, int],
    prompt_ids: list[int],
    device: str,
    *,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_p: float = 1.0,
    rep_penalty: float = 1.0,
) -> dict:
    was_training = model.training
    model.eval()
    max_ctx = model.config.block_size
    if len(prompt_ids) >= max_ctx:
        prompt_ids = prompt_ids[-(max_ctx - 1) :]
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = sids["<|eos|>"]
    ban = (sids["<|pad|>"], sids["<|user|>"], sids["<|assistant|>"])
    out_ids: list[int] = []
    eos_stopped = False
    for _ in range(max_new_tokens):
        x = ids[:, -max_ctx:]
        logits, _ = model(x, last_token_only=True)
        nxt_logits = logits[:, -1, :].float()
        if rep_penalty != 1.0 and out_ids:
            seen_ids = list(set(out_ids[-64:]))
            vals = nxt_logits[0, seen_ids]
            nxt_logits[0, seen_ids] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
        for b in ban:
            nxt_logits[:, b] = -float("inf")
        if temperature <= 0.0:
            nxt = int(torch.argmax(nxt_logits, dim=-1).item())
        else:
            scaled = nxt_logits / temperature
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cum_probs > top_p
                remove[..., 1:] = remove[..., :-1].clone()
                remove[..., 0] = False
                sorted_logits[remove] = -float("inf")
                scaled = torch.empty_like(scaled).scatter_(1, sorted_idx, sorted_logits)
            probs = F.softmax(scaled, dim=-1)
            nxt = int(torch.multinomial(probs, num_samples=1).item())
        if nxt == eos_id:
            eos_stopped = True
            break
        out_ids.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
    if was_training:
        model.train()
    text = tok.decode(out_ids, skip_special_tokens=False).strip()
    return {
        "text": text,
        "tokens": len(out_ids),
        "eos_stopped": eos_stopped,
        "rep4": round(_fourgram_rep(text), 4),
    }


@torch.inference_mode()
def generate_chat_reply(
    model,
    tok,
    sids: dict[str, int],
    user_text: str,
    device: str,
    *,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
) -> str:
    prompt_ids = (
        [sids["<|user|>"]]
        + tok.encode(user_text.strip(), add_special_tokens=False).ids
        + [sids["<|assistant|>"]]
    )
    return generate_chat_from_ids(
        model, tok, sids, prompt_ids, device, max_new_tokens=max_new_tokens, temperature=temperature
    )["text"]


def _load_frozen_probes(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@torch.inference_mode()
def evaluate_frozen_probes(
    model,
    tok,
    sids: dict[str, int],
    probes: dict,
    device: str,
    *,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_p: float = 1.0,
    rep_penalty: float = 1.0,
) -> dict:
    single_res: list[dict] = []
    for item in probes.get("single_turn", []):
        p_ids = (
            [sids["<|user|>"]]
            + tok.encode(item["prompt"].strip(), add_special_tokens=False).ids
            + [sids["<|assistant|>"]]
        )
        gen = generate_chat_from_ids(
            model, tok, sids, p_ids, device,
            max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, rep_penalty=rep_penalty,
        )
        single_res.append({
            "id": item["id"],
            "category": item.get("category"),
            "split": item.get("split", "unseen_eval"),
            "prompt": item["prompt"],
            **gen,
        })

    mt_res: list[dict] = []
    for item in probes.get("multi_turn", []):
        hist_ids: list[int] = []
        turns_out: list[dict] = []
        for turn_text in item["turns"]:
            hist_ids.append(sids["<|user|>"])
            hist_ids.extend(tok.encode(turn_text.strip(), add_special_tokens=False).ids)
            hist_ids.append(sids["<|assistant|>"])
            gen = generate_chat_from_ids(
                model, tok, sids, hist_ids, device,
                max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, rep_penalty=rep_penalty,
            )
            turns_out.append({"user": turn_text, **gen})
            hist_ids.extend(tok.encode(gen["text"], add_special_tokens=False).ids)
            hist_ids.append(sids["<|eos|>"])
        mt_res.append({
            "id": item["id"],
            "category": item.get("category"),
            "split": item.get("split", "unseen_eval"),
            "turns": turns_out,
        })

    all_replies = single_res + [t for m in mt_res for t in m["turns"]]
    eos_rate = sum(1 for r in all_replies if r["eos_stopped"]) / max(len(all_replies), 1)
    mean_rep4 = sum(r["rep4"] for r in all_replies) / max(len(all_replies), 1)
    mean_toks = sum(r["tokens"] for r in all_replies) / max(len(all_replies), 1)
    return {
        "probes_version": probes.get("version"),
        "stats": {
            "total_replies": len(all_replies),
            "eos_stop_rate": round(eos_rate, 4),
            "mean_4gram_rep": round(mean_rep4, 4),
            "mean_reply_tokens": round(mean_toks, 1),
        },
        "single_turn": single_res,
        "multi_turn": mt_res,
    }


def run_verify_gates(model, tok, sids: dict[str, int], device: str) -> None:
    """Verify exact special IDs, single shift, assistant+EOS mask isolation, causal attn, tiny overfit."""
    print("[SFT VERIFY] Running Stage 8 SFT verification gates...")
    assert {k: sids[k] for k in EXPECTED_SPECIAL_IDS} == EXPECTED_SPECIAL_IDS, f"Unexpected special IDs: {sids}"
    model.train()
    u_id, a_id, eos_id, pad_id = sids["<|user|>"], sids["<|assistant|>"], sids["<|eos|>"], sids["<|pad|>"]

    # Gate 1: Exact single shift + assistant/EOS-only mask isolation
    q_ids = tok.encode("What is 2+2?", add_special_tokens=False).ids
    r_ids = tok.encode("4.", add_special_tokens=False).ids
    seq1 = [u_id] + q_ids + [a_id] + r_ids + [eos_id]
    msk1 = [0] * (1 + len(q_ids) + 1) + [1] * (len(r_ids) + 1)
    T = len(seq1) + 4
    toks_a = torch.full((1, T), pad_id, dtype=torch.long, device=device)
    toks_b = torch.full((1, T), pad_id, dtype=torch.long, device=device)
    msk = torch.zeros((1, T), dtype=torch.uint8, device=device)
    toks_a[0, : len(seq1)] = torch.tensor(seq1, dtype=torch.long, device=device)
    toks_b[0, : len(seq1)] = torch.tensor(seq1, dtype=torch.long, device=device)
    toks_b[0, len(seq1) :] = min(42, model.config.vocab_size - 1)
    msk[0, : len(seq1)] = torch.tensor(msk1, dtype=torch.uint8, device=device)

    with torch.inference_mode():
        la, va = sft_forward_loss(model, toks_a, msk, False, torch.float32)
        lb, vb = sft_forward_loss(model, toks_b, msk, False, torch.float32)
    diff = abs(float(la.item()) - float(lb.item()))
    assert va == len(r_ids) + 1, f"Expected {len(r_ids)+1} valid assistant+EOS tokens, got {va}"
    assert va == vb and diff < 1e-6, f"Mask isolation FAILED: diff={diff}"
    print(f"  [PASS] Gate 1 (mask & EOS target count={va}, pad-mutation diff={diff:.2e})")

    # Gate 2: Future token cannot affect earlier logits (causal)
    with torch.inference_mode():
        t1 = toks_a[:, :-1].clone()
        t2 = t1.clone()
        t2[0, -1] = (int(t2[0, -1].item()) + 7) % model.config.vocab_size
        o1, _ = model(t1)
        o2, _ = model(t2)
        cdiff = float((o1[:, :-1, :] - o2[:, :-1, :]).abs().max().item())
    assert cdiff < 1e-5, f"Causal invariance FAILED: max_diff={cdiff}"
    print(f"  [PASS] Gate 2 (causal attention max_diff={cdiff:.2e})")

    # Gate 3: Tiny 1-example overfit proves assistant + EOS learning works end-to-end
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)
    init_loss = None
    final_loss = None
    for step in range(40):
        opt.zero_grad(set_to_none=True)
        loss, _ = sft_forward_loss(model, toks_a, msk, False, torch.float32)
        if step == 0:
            init_loss = float(loss.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        final_loss = float(loss.item())
    reply = generate_chat_reply(model, tok, sids, "What is 2+2?", device, max_new_tokens=16, temperature=0.0)
    assert final_loss < init_loss * 0.25, f"Overfit FAILED: {init_loss:.4f} -> {final_loss:.4f}"
    print(f"  [PASS] Gate 3 (tiny overfit: {init_loss:.4f} -> {final_loss:.4f} | greedy reply={reply!r})")


def _load_split(data_dir: Path, split: str, manifest: dict) -> tuple[np.ndarray, np.ndarray]:
    info = manifest["splits"][split]
    n = int(info["examples"])
    seq_len = int(info["seq_len"])
    tok_p = data_dir / info["tokens_file"]
    msk_p = data_dir / info["mask_file"]
    if "tokens_sha256" in info and file_sha256(tok_p) != info["tokens_sha256"]:
        raise ValueError(f"SFT tokens SHA-256 mismatch for {tok_p}")
    if "mask_sha256" in info and file_sha256(msk_p) != info["mask_sha256"]:
        raise ValueError(f"SFT mask SHA-256 mismatch for {msk_p}")
    toks = np.fromfile(tok_p, dtype="<u2").reshape(n, seq_len)
    mask = np.fromfile(msk_p, dtype="<u1").reshape(n, seq_len)
    return toks, mask


@torch.inference_mode()
def evaluate_sft_val(
    model,
    val_toks: np.ndarray,
    val_mask: np.ndarray,
    batch_size: int,
    device: str,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> float:
    was_training = model.training
    model.eval()
    tot_nll = 0.0
    tot_valid = 0
    for i in range(0, len(val_toks), batch_size):
        tb = torch.from_numpy(val_toks[i : i + batch_size].astype(np.int64)).to(device)
        mb = torch.from_numpy(val_mask[i : i + batch_size]).to(device)
        loss, nv = sft_forward_loss(model, tb, mb, use_amp, amp_dtype)
        if nv > 0:
            tot_nll += float(loss.item()) * nv
            tot_valid += nv
    if was_training:
        model.train()
    return tot_nll / max(tot_valid, 1)


def _get_lr(step: int, total_steps: int, peak_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return peak_lr * (step + 1) / max(warmup_steps, 1)
    if step >= total_steps:
        return min_lr
    prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("train", "verify"), default="train")
    ap.add_argument("--init-from", type=Path, required=True)
    ap.add_argument("--expected-sha256", type=str, default=None, help="Fail hard if parent SHA-256 differs.")
    ap.add_argument("--expected-step", type=int, default=None, help="Fail hard if parent step differs.")
    ap.add_argument("--data-dir", type=Path, default=Path("data/sft_grison_v2"))
    ap.add_argument("--probes-file", type=Path, default=REPO_ROOT / PROBES_REL)
    ap.add_argument("--run-id", type=str, default="GRISON-50M-SFT-V1")
    ap.add_argument("--out-dir", type=Path, default=Path("experiments/GRISON-50M-SFT-V1"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--min-lr", type=float, default=5e-6)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--microbatch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--precision", choices=("auto", "fp16", "bf16", "fp32"), default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-quarters", action="store_true", help="Save lightweight _q25/_q50/_q75_infer.pt milestones.")
    ap.add_argument("--run-probes", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not args.init_from.is_file():
        raise FileNotFoundError(f"Base checkpoint not found: {args.init_from}")
    parent_sha = file_sha256(args.init_from)
    if args.expected_sha256 and parent_sha.lower() != args.expected_sha256.strip().lower():
        raise ValueError(f"Parent SHA-256 mismatch! expected={args.expected_sha256} actual={parent_sha}")

    if args.precision == "auto":
        prec = ("bf16" if _has_native_bf16() else "fp16") if device == "cuda" else "fp32"
    else:
        prec = args.precision

    use_amp = (device == "cuda") and prec in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if prec == "bf16" else (torch.float16 if prec == "fp16" else torch.float32)
    use_scaler = (device == "cuda") and prec == "fp16"

    cfg, model, parent_meta, parent_step = _load_parent(args.init_from, device)
    if args.expected_step is not None and parent_step != args.expected_step:
        raise ValueError(f"Parent step mismatch! expected={args.expected_step} actual={parent_step}")
    tok_path = resolve_tokenizer_path(parent_meta["tokenizer"])
    tok, tok_sha = verify_tokenizer_file(
        tok_path,
        expected_sha256=parent_meta.get("tokenizer_sha256"),
        expected_vocab_size=cfg.vocab_size,
    )
    sids = get_special_token_ids(tok)
    if {k: sids[k] for k in EXPECTED_SPECIAL_IDS} != EXPECTED_SPECIAL_IDS:
        raise ValueError(f"Unexpected special token IDs: {sids}")

    if args.mode == "verify":
        run_verify_gates(model, tok, sids, device)
        return

    manifest = json.loads((args.data_dir / "sft_manifest.json").read_text(encoding="utf-8"))
    if manifest["tokenizer_sha256"] != tok_sha:
        raise ValueError(f"Tokenizer SHA mismatch: model={tok_sha} vs sft_data={manifest['tokenizer_sha256']}")

    tr_toks, tr_mask = _load_split(args.data_dir, "train", manifest)
    va_toks, va_mask = _load_split(args.data_dir, "val", manifest)
    n_train = len(tr_toks)
    eff_bs = args.microbatch * args.grad_accum
    steps_per_epoch = max(1, (n_train + eff_bs - 1) // eff_bs)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(round(total_steps * args.warmup_frac)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[SFT] run={args.run_id} | parent={args.init_from.name} (step={parent_step}, sha={parent_sha[:12]}) | device={device} ({prec})")
    print(f"[SFT] train={n_train:,} ex | val={len(va_toks):,} ex | eff_bs={eff_bs} seqs | steps={total_steps:,} (warmup={warmup_steps}) | lr={args.lr:.1e}->{args.min_lr:.1e}")

    probes = _load_frozen_probes(args.probes_file) if (args.run_probes and args.probes_file.is_file()) else None
    probes_parent = evaluate_frozen_probes(model, tok, sids, probes, device) if probes else None

    # Fresh AdamW (decouple weight decay from 1D norms/biases; role embeddings untouched)
    decay = [p for _, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay = [p for _, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": nodecay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    val0 = evaluate_sft_val(model, va_toks, va_mask, args.microbatch, device, use_amp, amp_dtype)
    print(f"[SFT] step    0/{total_steps} | val_loss={val0:.4f}", flush=True)
    best_val = val0
    best_step = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = [{"step": 0, "val_loss": val0}]

    t0 = time.perf_counter()
    step = 0
    skips = 0
    ep1_out: Path | None = None
    ep1_sha: str | None = None
    quarter_targets: dict[str, int] = {}
    if args.save_quarters and total_steps >= 4:
        for lbl, frac in (("q25", 0.25), ("q50", 0.50), ("q75", 0.75)):
            quarter_targets[lbl] = max(1, min(total_steps - 1, int(round(total_steps * frac))))
    quarter_saved: dict[str, dict] = {}
    rng = np.random.default_rng(args.seed)
    sft_meta = {
        **parent_meta,
        "sft_parent": str(args.init_from.name),
        "sft_parent_sha256": parent_sha,
        "sft_parent_step": parent_step,
        "sft_dataset": manifest["version"],
        "sft_format": "<|user|>{q}<|assistant|>{a}<|eos|>",
        "sft_train_examples": n_train,
    }
    model.train()
    for ep in range(args.epochs):
        order = rng.permutation(n_train)
        for bi in range(0, n_train, eff_bs):
            batch_idx = order[bi : bi + eff_bs]
            lr = _get_lr(step, total_steps, args.lr, args.min_lr, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            optimizer.zero_grad(set_to_none=True)

            sub_batches = [batch_idx[j : j + args.microbatch] for j in range(0, len(batch_idx), args.microbatch)]
            total_valid = sum(int(tr_mask[sb, 1:].sum()) for sb in sub_batches)
            loss_acc = 0.0
            if total_valid > 0:
                for sb in sub_batches:
                    tb = torch.from_numpy(tr_toks[sb].astype(np.int64)).to(device)
                    mb = torch.from_numpy(tr_mask[sb]).to(device)
                    loss, nv = sft_forward_loss(model, tb, mb, use_amp, amp_dtype)
                    if nv > 0:
                        scaled = loss * (nv / total_valid)
                        scaler.scale(scaled).backward()
                        loss_acc += float(loss.item()) * (nv / total_valid)
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                prev_scale = scaler.get_scale() if use_scaler else 1.0
                scaler.step(optimizer)
                scaler.update()
                if use_scaler and scaler.get_scale() < prev_scale:
                    skips += 1

            step += 1
            if step % 25 == 0 or step == total_steps:
                dt = time.perf_counter() - t0
                print(f"  step {step:4d}/{total_steps} | ep={ep+1} | loss={loss_acc:.4f} | lr={lr:.2e} | skips={skips} | {dt:.1f}s", flush=True)
            if (args.eval_every > 0 and step % args.eval_every == 0) or step == total_steps:
                vl = evaluate_sft_val(model, va_toks, va_mask, args.microbatch, device, use_amp, amp_dtype)
                history.append({"step": step, "val_loss": vl})
                tag = ""
                if vl < best_val:
                    best_val = vl
                    best_step = step
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    tag = " [BEST]"
                print(f"  -> [val] step={step} val_loss={vl:.4f}{tag}", flush=True)
            for qlbl, qstep in quarter_targets.items():
                if step == qstep and qlbl not in quarter_saved:
                    qout = args.ckpt_dir / f"{args.run_id}_{qlbl}_infer.pt"
                    export_inference_checkpoint(
                        {"model": model.state_dict(), "config": asdict(cfg), "meta": {**sft_meta, "sft_milestone": qlbl}, "step": step, "best_val_bpb": None},
                        qout,
                    )
                    qsha = file_sha256(qout)
                    quarter_saved[qlbl] = {"step": step, "file": qout.name, "sha256": qsha}
                    print(f"  -> [ckpt] saved {qlbl} milestone: {qout.name} (step={step}, sha={qsha[:12]})", flush=True)
        if args.epochs >= 2 and ep == 0:
            ep1_out = args.ckpt_dir / f"{args.run_id}_ep1_infer.pt"
            export_inference_checkpoint(
                {"model": model.state_dict(), "config": asdict(cfg), "meta": {**sft_meta, "sft_epoch": 1}, "step": step, "best_val_bpb": None},
                ep1_out,
            )
            ep1_sha = file_sha256(ep1_out)
            print(f"  -> [ckpt] saved epoch-1 checkpoint: {ep1_out.name} (step={step}, sha={ep1_sha[:12]})", flush=True)

    last_out = args.ckpt_dir / f"{args.run_id}_last_infer.pt"
    export_inference_checkpoint(
        {"model": model.state_dict(), "config": asdict(cfg), "meta": sft_meta, "step": step, "best_val_bpb": None},
        last_out,
    )
    best_out = args.ckpt_dir / f"{args.run_id}_best_infer.pt"
    export_inference_checkpoint(
        {"model": best_state, "config": asdict(cfg), "meta": sft_meta, "step": best_step, "best_val_bpb": None},
        best_out,
    )

    probes_last = evaluate_frozen_probes(model, tok, sids, probes, device) if probes else None
    probes_best = None
    probes_best_sampled = None
    if probes:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        probes_best = evaluate_frozen_probes(model, tok, sids, probes, device)
        torch.manual_seed(args.seed)
        probes_best_sampled = evaluate_frozen_probes(
            model, tok, sids, probes, device, temperature=0.5, top_p=0.9, rep_penalty=1.12
        )
        print(
            f"\n=== PROBES STATS | parent={probes_parent['stats']} | best_greedy={probes_best['stats']} "
            f"| best_sampled={probes_best_sampled['stats']} | last_greedy={probes_last['stats']} ==="
        )
        for item in probes_best_sampled["single_turn"][:10]:
            print(f"[{item['split']}] U: {item['prompt']}\n  G (eos={item['eos_stopped']}, rep={item['rep4']}): {item['text']}")

    summary = {
        "run_id": args.run_id,
        "parent": str(args.init_from.name),
        "parent_sha256": parent_sha,
        "parent_step": parent_step,
        "steps": step,
        "skips": skips,
        "precision": prec,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "epochs": args.epochs,
        "eff_batch_seqs": eff_bs,
        "val_loss_step0": val0,
        "best_val_loss": best_val,
        "best_step": best_step,
        "train_seconds": round(time.perf_counter() - t0, 2),
        "history": history,
        "best_infer_sha256": file_sha256(best_out),
        "last_infer_sha256": file_sha256(last_out),
        "ep1_infer_sha256": ep1_sha,
        "quarter_milestones": quarter_saved,
        "probes_parent": probes_parent,
        "probes_best": probes_best,
        "probes_best_sampled": probes_best_sampled,
        "probes_last": probes_last,
    }
    (args.out_dir / "sft_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SFT] DONE in {summary['train_seconds']}s | best_val={best_val:.4f} @ step {best_step} | saved {best_out.name} & {last_out.name}")


if __name__ == "__main__":
    main()
