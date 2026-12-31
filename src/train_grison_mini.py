"""Unified, config-driven, resumable trainer for Grison models (Mini through Grison-50M+).

Key guarantees (Codex Stage 6F & English V2 audits):
- Architecture selected via validated JSON config (--config configs/...json) with exact
  expected parameter count verification (also defaults to mini_{vocab}.json via --vocab).
- Enforces full dataset manifest integrity (train/val SHA-256, tokenizer SHA-256, dtype,
  offsets, EOS counts) BEFORE training begins.
- Strict exact-resume compatibility across all 26 metadata keys + valid block_order
  permutation + cursor consistency; --resume fails loudly if checkpoint is missing.
- Safe run ID validation & full artifact collision checks (best/last/recovery/infer/logs).
- Reconciles metrics.jsonl on resume to avoid duplicate/trailing entries after a crash.
- Persists cumulative lifetime timing counters separately from session timers so resumed
  throughput is accurate; handles completed-run resume cleanly.
- Rotating time-based recovery checkpoints (_recovery_a/_recovery_b) decoupled from eval.
- True token-weighted interval loss + pre-clip mean/max grad norm + clipped fraction.
- Shared run_optimizer_update used identically by production training and verification tests.
"""

import argparse
import importlib.util
import json
import math
import os
import random
import shlex
import subprocess
import tempfile
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from artifacts import (
    CHECKPOINT_FORMAT_VERSION,
    SAMPLER_VERSION,
    SCHEDULE_VERSION,
    GrisonConfig,
    GrisonModel,
    build_model,
    config_from_dict,
    discover_best_recovery_checkpoint,
    export_inference_checkpoint,
    file_sha256,
    get_git_commit,
    get_special_token_ids,
    json_sha256,
    load_model_config,
    load_trusted_training_checkpoint,
    portable_relpath,
    query_gpu_telemetry,
    reconcile_jsonl_log,
    resolve_tokenizer_path,
    validate_run_id,
    verify_dataset_manifest,
    verify_init_from_compat,
    verify_resume_compat,
    verify_tokenizer_file,
)
from eval_bpb import evaluate_bpb, format_eval_summary
from model import GPT, GPTConfig
from sampling import generate_completion

PROMPTS = [
    "Once upon a time, a small",
    "The solar system consists of",
    "Photosynthesis is the process by which",
]


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_native_bf16() -> tuple[bool, str]:
    """Return (supported, method) rejecting software BF16 emulation on SM < 8.0 GPUs."""
    if not torch.cuda.is_available():
        return False, "no_cuda"
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False)), "torch_including_emulation_false"
    except TypeError:
        p = torch.cuda.get_device_properties(0)
        return bool(p.major >= 8 and torch.cuda.is_bf16_supported()), f"compat_sm_{p.major}.{p.minor}"


def get_rng_state(device_idx: int | None = None) -> dict:
    if torch.cuda.is_available():
        cuda_state = (
            [torch.cuda.get_rng_state(device_idx).cpu()]
            if device_idx is not None
            else [t.cpu() for t in torch.cuda.get_rng_state_all()]
        )
    else:
        cuda_state = None
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu(),
        "torch_cuda": cuda_state,
    }


def set_rng_state(state: dict, device_idx: int | None = None):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        cuda_states = state["torch_cuda"]
        if device_idx is not None:
            idx = 0 if len(cuda_states) == 1 else min(device_idx, len(cuda_states) - 1)
            torch.cuda.set_rng_state(cuda_states[idx].cpu(), device_idx)
        else:
            torch.cuda.set_rng_state_all([t.cpu() for t in cuda_states])


def get_lr(step: int, total_steps: int, peak_lr: float, min_lr: float, warmup_steps: int) -> float:
    """Endpoint-exact linear warmup + cosine decay.

    - Warmup hits peak_lr exactly once at step = warmup_steps - 1.
    - Cosine decay reaches min_lr exactly at step = total_steps - 1.
    """
    if total_steps <= 1:
        return peak_lr
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    decay_steps = total_steps - warmup_steps
    if decay_steps <= 0:
        return min_lr
    progress = float(step - warmup_steps + 1) / float(decay_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (peak_lr - min_lr)


def atomic_torch_save(obj: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class BlockBatchLoader:
    """Single-transfer [B, T+1] loader supporting memmap (CPU) or GPU-resident storage."""

    def __init__(self, bin_path: Path, block_size: int, device: str, mode: str = "memmap"):
        self.block_size = block_size
        self.device = device
        self.mode = mode
        self.mm = np.memmap(bin_path, dtype="<u2", mode="r")
        self.num_tokens = len(self.mm)
        self.num_blocks = (self.num_tokens - 1) // block_size
        self.omitted_tail = (self.num_tokens - 1) % block_size

        self.gpu_tokens = None
        self.offsets = None
        if mode == "gpu":
            # PyTorch CUDA indexing does not support uint16; int32 works cleanly.
            raw = torch.from_numpy(np.asarray(self.mm, dtype=np.int32).copy())
            self.gpu_tokens = raw.to(device)
            self.offsets = torch.arange(block_size + 1, device=device, dtype=torch.long)

    def get_batch(self, block_ids: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "gpu":
            starts = torch.from_numpy(block_ids.astype(np.int64) * self.block_size).to(self.device)
            idx = starts[:, None] + self.offsets[None, :]
            t_batch = self.gpu_tokens[idx].long()
        else:
            rows = np.stack([
                self.mm[int(bid) * self.block_size : int(bid) * self.block_size + self.block_size + 1]
                for bid in block_ids
            ]).astype(np.int64, copy=False)
            t_batch = torch.from_numpy(rows).to(self.device, non_blocking=True)
        return t_batch[:, :-1], t_batch[:, 1:]

    def close(self):
        if getattr(self, "mm", None) is not None and getattr(self.mm, "_mmap", None) is not None:
            self.mm._mmap.close()
        self.mm = None


def build_model_config(vocab_size: int, block_size: int = 256, use_sdpa: bool = False, dropout: float = 0.1) -> GPTConfig:
    """Legacy helper retained for unit tests."""
    return GPTConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=6,
        n_head=4,
        n_embd=160,
        dropout=dropout,
        use_sdpa=use_sdpa,
    )


class _LossOnlyWrapper(torch.nn.Module):
    """Thin training-only wrapper returning scalar loss so Inductor fuses cleanly without logits output."""

    def __init__(self, model: GrisonModel, bf16_resid: bool = False):
        super().__init__()
        self.model = model
        self.bf16_resid = bf16_resid

    def forward(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        _, loss = self.model(idx, targets, bf16_resid=self.bf16_resid, loss_only=True)
        return loss


def maybe_compile_loss_fn(
    model: torch.nn.Module,
    *,
    enabled: bool,
    bf16_resid: bool,
    device: str,
    fullgraph: bool = True,
) -> tuple[torch.nn.Module | None, str]:
    """Build opt-in torch.compile(inductor) loss wrapper with clean eager fallback."""
    if not enabled:
        return None, "eager"
    if not str(device).startswith("cuda"):
        print("  [compile] CUDA unavailable; falling back to eager mode.")
        return None, "eager_fallback_no_cuda"
    base_model = model.module if isinstance(model, DDP) else model
    if getattr(base_model.config, "architecture", "gpt_v1") != "grison_v2":
        print("  [compile] Opt-in compile path targets Grison V2; falling back to eager mode.")
        return None, "eager_fallback_arch"
    if importlib.util.find_spec("triton") is None:
        print("  [compile] Triton not installed in current environment; falling back to eager mode.")
        return None, "eager_fallback_no_triton"
    try:
        wrapper = _LossOnlyWrapper(model, bf16_resid=bf16_resid)
        compiled = torch.compile(wrapper, backend="inductor", dynamic=False, fullgraph=fullgraph)
        return compiled, "inductor"
    except Exception as exc:
        print(f"  [compile] torch.compile setup failed ({type(exc).__name__}: {exc}); falling back to eager mode.")
        return None, "eager_fallback_error"


def make_optimizer(
    model: torch.nn.Module,
    lr: float,
    betas: tuple[float, float] = (0.9, 0.95),
    weight_decay: float = 0.1,
    fused: bool = False,
    pg_weight_decay: bool = False,
) -> torch.optim.Optimizer:
    kwargs: dict = {"lr": lr, "betas": betas}
    if fused:
        kwargs["fused"] = True
    if pg_weight_decay:
        decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
        nodecay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": nodecay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, **kwargs)
    kwargs["weight_decay"] = weight_decay
    return torch.optim.AdamW(model.parameters(), **kwargs)


def run_optimizer_update(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: BlockBatchLoader,
    update_bids: np.ndarray,
    microbatch: int,
    lr: float,
    grad_clip: float,
    use_bf16: bool,
    device: str,
    bf16_resid: bool = False,
    loss_only: bool = False,
    compiled_loss_fn: torch.nn.Module | None = None,
    use_fp16: bool = False,
    scaler: torch.amp.GradScaler | None = None,
    ddp_active: bool = False,
    ddp_rank: int = 0,
    ddp_world_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, bool, int]:
    """Shared optimizer update used identically by production training and resume tests.

    Supports single-GPU (FP32 / BF16 / FP16+GradScaler) and multi-GPU DDP (exact global
    loss weighting across ranks, FP32 master weights, GradScaler overflow tracking).
    Keeps original `model` for partial tail batches (so static-shape Inductor graphs never
    recompile/error) and preserves FP32 master weights & optimizer state.
    Returns (detached_loss_gpu, pre_clip_grad_norm_gpu, was_applied, global_target_count).
    """
    for pg in optimizer.param_groups:
        pg["lr"] = lr

    block_size = loader.block_size
    total_targets = int(len(update_bids) * block_size)
    base_model = model.module if isinstance(model, DDP) else model
    is_v2 = getattr(base_model.config, "architecture", "gpt_v1") == "grison_v2"
    use_amp = bool(use_bf16 or use_fp16)
    amp_dtype = torch.float16 if use_fp16 else torch.bfloat16
    use_scaler = bool(use_fp16 and scaler is not None)
    eff_bf16_resid = bool(bf16_resid and use_bf16 and not use_fp16)

    rank_bids = update_bids[ddp_rank::ddp_world_size] if ddp_active else update_bids
    ddp_scale = float(ddp_world_size) if ddp_active else 1.0

    optimizer.zero_grad(set_to_none=True)
    loss_acc = torch.zeros((), dtype=torch.float32, device=device)

    for i in range(0, len(rank_bids), microbatch):
        mb_bids = rank_bids[i : i + microbatch]
        bx, by = loader.get_batch(mb_bids)
        local_weight = (len(mb_bids) * block_size) / float(max(total_targets, 1))
        grad_weight = local_weight * ddp_scale
        use_compiled = compiled_loss_fn is not None and len(mb_bids) == microbatch

        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                if use_compiled:
                    loss = compiled_loss_fn(bx, by)
                elif is_v2 and (eff_bf16_resid or loss_only):
                    _, loss = model(bx, by, bf16_resid=eff_bf16_resid, loss_only=loss_only)
                else:
                    _, loss = model(bx, by)
        else:
            if use_compiled:
                loss = compiled_loss_fn(bx, by)
            elif is_v2 and (eff_bf16_resid or loss_only):
                _, loss = model(bx, by, bf16_resid=eff_bf16_resid, loss_only=loss_only)
            else:
                _, loss = model(bx, by)

        if use_scaler:
            scaler.scale(loss * grad_weight).backward()
        else:
            (loss * grad_weight).backward()
        loss_acc = loss_acc + loss.detach().float() * local_weight

    if ddp_active and len(rank_bids) == 0:
        # Rare tiny tail (< world_size blocks): keep DDP allreduce synchronized with zero grad.
        dummy = sum(p.sum() * 0.0 for p in model.parameters())
        if use_scaler:
            scaler.scale(dummy).backward()
        else:
            dummy.backward()

    if ddp_active:
        dist.all_reduce(loss_acc, op=dist.ReduceOp.SUM)

    if use_scaler:
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scale_before = float(scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        scale_after = float(scaler.get_scale())
        applied = bool(torch.isfinite(grad_norm).item() and scale_after >= scale_before)
        if not applied:
            optimizer.zero_grad(set_to_none=True)
    else:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        applied = bool(torch.isfinite(grad_norm).item())
        if applied:
            optimizer.step()
        else:
            optimizer.zero_grad(set_to_none=True)
    return loss_acc, grad_norm.detach().float(), applied, total_targets


def checkpoint_run_id(ckpt: dict, path: Path) -> str:
    explicit = ckpt.get("run_id") or ckpt.get("meta", {}).get("run_id")
    if explicit:
        return explicit
    for suffix in ("_best", "_last", "_recovery_a", "_recovery_b", "_infer"):
        if path.stem.endswith(suffix):
            return path.stem.removesuffix(suffix)
    return path.stem


def save_checkpoint(
    path: Path,
    model: GrisonModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    total_updates: int,
    block_order: np.ndarray,
    cursor: int,
    meta: dict,
    val_history: list,
    best_val_bpb: float,
    counters: dict,
    timing: dict,
    run_uuid: str,
    *,
    scaler: torch.amp.GradScaler | None = None,
    rng_state_by_rank: list[dict] | None = None,
    best_v3dev_bpb: float | None = None,
    v3dev_history: list | None = None,
):
    raw_model = model.module if isinstance(model, DDP) else model
    rng_primary = rng_state_by_rank[0] if rng_state_by_rank else get_rng_state()
    payload = {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "checkpoint_kind": "training",
        "run_id": meta.get("run_id"),
        "run_uuid": run_uuid,
        "model": raw_model.state_dict(),
        "config": asdict(raw_model.config),
        "optimizer": optimizer.state_dict(),
        "grad_scaler": scaler.state_dict() if scaler is not None else None,
        "step": step,
        "total_updates": total_updates,
        "block_order": block_order,
        "cursor": cursor,
        "rng_state": rng_primary,
        "rng_state_by_rank": rng_state_by_rank,
        "meta": meta,
        "val_history": val_history,
        "best_val_bpb": best_val_bpb,
        "best_v3dev_bpb": (None if best_v3dev_bpb is None else float(best_v3dev_bpb)),
        "v3dev_history": ([] if v3dev_history is None else list(v3dev_history)),
        "counters": counters,
        "timing": timing,
    }
    atomic_torch_save(payload, path)


def _run_sync_hook(sync_cmd: str, ckpt_path: Path, run_id: str, step: int) -> None:
    """Best-effort rank-0 durable sync hook (shell=False; never aborts training on transient failure)."""
    if not sync_cmd:
        return
    try:
        tokens = shlex.split(sync_cmd, posix=(os.name != "nt"))
        if not tokens:
            return
        mapping = {"{ckpt}": str(ckpt_path), "{run_id}": str(run_id), "{step}": str(step)}
        argv: list[str] = []
        for tok in tokens:
            if os.name == "nt" and len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
                tok = tok[1:-1]
            for k, v in mapping.items():
                tok = tok.replace(k, v)
            argv.append(tok)
        res = subprocess.run(argv, shell=False, check=False, timeout=300)
        if res.returncode == 0:
            print(f"  [sync] OK (step={step}, ckpt={ckpt_path.name})")
        else:
            print(f"  [sync] WARNING exit={res.returncode} (step={step}, continuing training)")
    except Exception as exc:
        print(f"  [sync] WARNING {type(exc).__name__}: {exc} (continuing training)")


def build_run_meta(
    model_config_name: str,
    data_dir: Path,
    tok_path: Path,
    tok_sha: str,
    special_ids: dict[str, int],
    cfg: GrisonConfig,
    loader: BlockBatchLoader,
    args,
    use_bf16: bool,
    total_updates: int,
    warmup_steps: int,
    min_lr: float,
    blocks_per_update: int,
    *,
    precision_str: str | None = None,
    world_size: int = 1,
) -> dict:
    eff_prec = precision_str if precision_str is not None else ("bf16" if use_bf16 else "fp32")
    grad_accum = blocks_per_update // (args.microbatch * max(world_size, 1))
    meta = {
        "model_config_name": model_config_name,
        "architecture": getattr(cfg, "architecture", "gpt_v1"),
        "dataset_version": portable_relpath(data_dir),
        "manifest_sha256": file_sha256(data_dir / "manifest.json"),
        "train_bin_sha256": file_sha256(data_dir / "train.bin"),
        "val_bin_sha256": file_sha256(data_dir / "val.bin"),
        "tokenizer": portable_relpath(tok_path),
        "tokenizer_sha256": tok_sha,
        "vocab_size": cfg.vocab_size,
        "special_token_ids": special_ids,
        "block_size": cfg.block_size,
        "dropout": float(cfg.dropout),
        "precision": eff_prec,
        "use_sdpa": bool(cfg.use_sdpa),
        "effective_tokens": int(args.effective_tokens),
        "microbatch": int(args.microbatch),
        "grad_accum_steps": int(grad_accum),
        "optimizer_type": (
            ("AdamW_fused_pgwd" if args.fused_adamw else "AdamW_pgwd")
            if getattr(args, "pg_weight_decay", False)
            else ("AdamW_fused" if args.fused_adamw else "AdamW")
        ),
        "betas": [0.9, 0.95],
        "weight_decay": float(args.weight_decay),
        "grad_clip": float(args.grad_clip),
        "peak_lr": float(args.lr),
        "min_lr": float(min_lr),
        "warmup_steps": int(warmup_steps),
        "total_updates": int(total_updates),
        "schedule_version": SCHEDULE_VERSION,
        "num_blocks": int(loader.num_blocks),
        "omitted_tail_tokens": int(loader.omitted_tail),
        "sampler_version": SAMPLER_VERSION,
        "seed": int(args.seed),
        "loader_mode": args.loader,
        "git_commit": get_git_commit(),
    }
    if world_size > 1:
        meta["ddp_world_size"] = int(world_size)
    if getattr(cfg, "architecture", "gpt_v1") == "grison_v2":
        meta.update({
            "n_kv_head": int(cfg.n_kv_head),
            "intermediate_size": int(cfg.intermediate_size),
            "rmsnorm_eps": float(cfg.rmsnorm_eps),
            "rope_theta": float(cfg.rope_theta),
            "swiglu_fused": bool(cfg.swiglu_fused),
            "gqa_mode": str(cfg.gqa_mode),
        })
    if getattr(args, "bf16_resid", False) and eff_prec == "bf16":
        meta["bf16_resid"] = True
    if getattr(args, "loss_only", False) or getattr(args, "compile", False):
        meta["loss_only"] = True
    if getattr(args, "compile", False):
        meta["compile"] = True
    return meta


def resolve_config_and_data(args) -> tuple[str, GrisonConfig, int, Path]:
    if args.config:
        cfg_path = Path(args.config)
        sdpa_override = True if args.sdpa else None
        dropout_override = args.dropout if args.dropout is not None else None
        cfg_name, cfg, expected_params = load_model_config(
            cfg_path, dropout_override=dropout_override, sdpa_override=sdpa_override
        )
    else:
        cfg_path = Path("configs") / f"mini_{args.vocab}.json"
        dropout_override = args.dropout if args.dropout is not None else None
        cfg_name, cfg, expected_params = load_model_config(
            cfg_path, dropout_override=dropout_override, sdpa_override=args.sdpa
        )
    data_dir = Path(args.data_dir) if args.data_dir else (Path("data/prepared") / args.vocab)
    return cfg_name, cfg, expected_params, data_dir


def validate_hyperparams(args, cfg: GrisonConfig, world_size: int = 1):
    if args.microbatch <= 0:
        raise ValueError(f"--microbatch must be > 0, got {args.microbatch}")
    if args.effective_tokens <= 0:
        raise ValueError(f"--effective-tokens must be > 0, got {args.effective_tokens}")
    if args.lr <= 0:
        raise ValueError(f"--lr must be > 0, got {args.lr}")
    if args.weight_decay < 0:
        raise ValueError(f"--weight-decay must be >= 0, got {args.weight_decay}")
    if args.grad_clip <= 0:
        raise ValueError(f"--grad-clip must be > 0, got {args.grad_clip}")
    if args.effective_tokens % cfg.block_size != 0:
        raise ValueError(f"--effective-tokens ({args.effective_tokens}) must be divisible by block_size ({cfg.block_size}).")
    blocks_per_update = args.effective_tokens // cfg.block_size
    denom = args.microbatch * max(world_size, 1)
    if blocks_per_update % denom != 0:
        raise ValueError(
            f"blocks_per_update ({blocks_per_update}) must be divisible by --microbatch * world_size ({denom})."
        )
    if args.save_interval_sec < 0:
        raise ValueError(f"--save-interval-sec must be >= 0, got {args.save_interval_sec}")


def check_artifact_collisions(paths: list[Path], exp_dir: Path, run_id: str, overwrite: bool):
    if overwrite:
        return
    conflicts = [str(p) for p in paths if p.exists()]
    if exp_dir.exists() and any(exp_dir.iterdir()):
        conflicts.append(str(exp_dir))
    if conflicts:
        raise FileExistsError(
            f"Refusing to overwrite existing artifacts for run_id={run_id!r}: {conflicts}. "
            "Choose a new --run-id, pass --resume, or pass --overwrite explicitly."
        )


def finalize_run_artifacts(
    run_id: str,
    run_uuid: str,
    meta: dict,
    best_path: Path,
    last_path: Path,
    infer_path: Path,
    exp_dir: Path,
    model: GrisonModel,
    tok,
    eos_id: int,
    ban_ids: tuple[int, ...],
    device: str,
    loader: BlockBatchLoader,
    manifest: dict,
    counters: dict,
    timing: dict,
    val_history: list,
    best_val_bpb: float,
    peak_alloc: float,
    peak_res: float,
    session_tokens: int,
    session_train_seconds: float,
    force: bool = False,
    last_infer_path: Path | None = None,
    best_v3dev_bpb: float | None = None,
    v3dev_history: list | None = None,
) -> None:
    """Idempotent artifact finalization: regenerates missing infer/samples/summary from best.pt."""
    exp_dir.mkdir(parents=True, exist_ok=True)
    summary_path = exp_dir / "summary.json"
    samples_path = exp_dir / "samples.txt"
    src_best = best_path if best_path.is_file() else last_path
    best_ckpt = load_trusted_training_checkpoint(src_best, device)

    if force or not infer_path.is_file():
        export_inference_checkpoint(best_ckpt, infer_path)

    if last_infer_path is not None and (force or not last_infer_path.is_file()) and last_path.is_file():
        last_ckpt = load_trusted_training_checkpoint(last_path, "cpu")
        export_inference_checkpoint(last_ckpt, last_infer_path)
        del last_ckpt

    if force or not samples_path.is_file():
        model.load_state_dict(best_ckpt["model"])
        model.eval()
        samples = [
            {
                "prompt": p,
                "output": generate_completion(
                    model, tok, p, eos_id, device,
                    max_new_tokens=70, temperature=0.8, top_k=40,
                    ban_token_ids=ban_ids, seed=999,
                ),
            }
            for p in PROMPTS
        ]
        samples_path.write_text(
            "\n\n".join(f"PROMPT: {s['prompt']}\nOUTPUT: {s['output']}" for s in samples),
            encoding="utf-8",
        )

    if force or not summary_path.is_file():
        total_bytes_train = manifest["splits"]["train"]["utf8_bytes"]
        cov = counters["tokens_consumed"] / max(loader.num_blocks * model.config.block_size, 1)
        est_bytes_processed = total_bytes_train * cov
        life_train_tps = counters["tokens_consumed"] / max(timing["train_seconds"], 1e-6)
        life_e2e_tps = counters["tokens_consumed"] / max(timing["job_seconds"], 1e-6)
        best_step = None
        if val_history:
            best_entry = min(
                (e for e in val_history if isinstance(e, dict) and isinstance(e.get("bpb"), (int, float))),
                key=lambda e: e["bpb"],
                default=None,
            )
            if best_entry is not None:
                best_step = best_entry.get("step")
        v3_hist = list(v3dev_history or [])
        best_v3_step = None
        best_v3_val = best_v3dev_bpb if (best_v3dev_bpb is not None and math.isfinite(best_v3dev_bpb)) else None
        if v3_hist:
            best_v3_entry = min(
                (e for e in v3_hist if isinstance(e, dict) and isinstance(e.get("bpb"), (int, float))),
                key=lambda e: e["bpb"],
                default=None,
            )
            if best_v3_entry is not None:
                best_v3_step = best_v3_entry.get("step")
                if best_v3_val is None:
                    best_v3_val = float(best_v3_entry["bpb"])
        summary = {
            "run_id": run_id,
            "run_uuid": run_uuid,
            "meta": meta,
            "best_val_bpb": best_val_bpb,
            "best_step": best_step,
            "best_v3dev_bpb": best_v3_val,
            "best_v3dev_step": best_v3_step,
            "counters": counters,
            "timing": timing,
            "throughput": {
                "lifetime_train_tok_per_sec": life_train_tps,
                "lifetime_e2e_tok_per_sec": life_e2e_tps,
                "session_train_tok_per_sec": session_tokens / max(session_train_seconds, 1e-6),
                "est_train_bytes_per_sec": est_bytes_processed / max(timing["train_seconds"], 1e-6),
            },
            "peak_vram_mb": {"allocated": peak_alloc, "reserved": peak_res},
            "checkpoints": {
                "best": portable_relpath(best_path),
                "last": portable_relpath(last_path),
                "infer": portable_relpath(infer_path),
                **({"last_infer": portable_relpath(last_infer_path)} if last_infer_path is not None else {}),
            },
            "val_history": val_history,
            "v3dev_history": v3_hist,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def verify_resume_suite(data_dir: Path, device: str, target_cfg: GrisonConfig | None = None, target_name: str = "verify_cfg"):
    """Run shared-path exact resume tests using the ACTUAL selected architecture config."""
    manifest = verify_dataset_manifest(data_dir, check_eos_counts=False)
    tok_path = resolve_tokenizer_path(manifest["tokenizer"])
    tok, tok_sha = verify_tokenizer_file(
        tok_path,
        expected_sha256=manifest["tokenizer_sha256"],
        expected_vocab_size=manifest["vocab_size"],
    )
    special_ids = get_special_token_ids(tok)
    base_cfg = target_cfg if target_cfg is not None else build_model_config(manifest["vocab_size"], block_size=256)
    loader = BlockBatchLoader(data_dir / "train.bin", base_cfg.block_size, device, mode="memmap")

    # Use smaller horizons for 50M+ configs so verification stays fast while testing exact arch.
    is_large = base_cfg.n_embd >= 384
    if is_large:
        mb_default, eff_default, total_updates, split_step = 8, 8192, 12, 6
        cases = [("bf16_sdpa_fused_target", True, True, True, mb_default, eff_default, 2e-2, 2e-3)]
        if device != "cuda" or not torch.cuda.is_bf16_supported():
            cases = [("fp32_manual_target", False, False, False, 2, 2048, 1e-5, 1e-5)]
    else:
        total_updates, split_step = 20, 10
        cases = [
            ("fp32_manual_accum", False, False, False, 2, 1024, 1e-6, 1e-6),
            ("fp32_sdpa_accum", False, True, False, 2, 1024, 1e-5, 1e-5),
            ("bf16_sdpa_accum", True, True, False, 2, 1024, 2e-2, 2e-3),
        ]
        if device == "cuda" and torch.cuda.is_bf16_supported():
            cases.append(("bf16_sdpa_fused", True, True, True, 2, 1024, 2e-2, 2e-3))

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / "resume.pt"
            for name, use_bf16, use_sdpa, fused, mb, eff_toks, loss_tol, param_tol in cases:
                if use_bf16 and (device != "cuda" or not torch.cuda.is_bf16_supported()):
                    continue
                cfg = config_from_dict({**asdict(base_cfg), "use_sdpa": use_sdpa})
                blocks_per_update = eff_toks // cfg.block_size
                warmup_steps = 2
                peak_lr, min_lr = 3e-4, 3e-5

                ns = argparse.Namespace(
                    effective_tokens=eff_toks, microbatch=mb, fused_adamw=fused,
                    weight_decay=0.1, grad_clip=1.0, lr=peak_lr, seed=123, loader="memmap",
                )
                meta = build_run_meta(
                    target_name, data_dir, tok_path, tok_sha, special_ids, cfg, loader,
                    ns, use_bf16, total_updates, warmup_steps, min_lr, blocks_per_update,
                )

                def step_bids(order, cur, step_idx):
                    if step_idx == total_updates - 1 and blocks_per_update > 1:
                        return order[cur : cur + blocks_per_update - 1]
                    return order[cur : cur + blocks_per_update]

                # Run A: uninterrupted
                seed_all(123)
                m_a = build_model(cfg).to(device)
                o_a = make_optimizer(m_a, peak_lr, (0.9, 0.95), 0.1, fused=fused)
                ord_a = np.random.default_rng(123).permutation(loader.num_blocks)
                cur_a, losses_a, lrs_a = 0, [], []
                for s in range(total_updates):
                    bids = step_bids(ord_a, cur_a, s)
                    lr = get_lr(s, total_updates, peak_lr, min_lr, warmup_steps)
                    loss_t, _, applied, _ = run_optimizer_update(m_a, o_a, loader, bids, mb, lr, 1.0, use_bf16, device)
                    assert applied
                    cur_a += len(bids)
                    losses_a.append(float(loss_t.item()))
                    lrs_a.append(lr)

                # Run B: split_step -> save -> reload -> remainder
                seed_all(123)
                m_b = build_model(cfg).to(device)
                o_b = make_optimizer(m_b, peak_lr, (0.9, 0.95), 0.1, fused=fused)
                ord_b = np.random.default_rng(123).permutation(loader.num_blocks)
                cur_b, losses_b, lrs_b = 0, [], []
                for s in range(split_step):
                    bids = step_bids(ord_b, cur_b, s)
                    lr = get_lr(s, total_updates, peak_lr, min_lr, warmup_steps)
                    loss_t, _, applied, _ = run_optimizer_update(m_b, o_b, loader, bids, mb, lr, 1.0, use_bf16, device)
                    assert applied
                    cur_b += len(bids)
                    losses_b.append(float(loss_t.item()))
                    lrs_b.append(lr)

                save_checkpoint(
                    tmp_path, m_b, o_b, split_step, total_updates, ord_b, cur_b, meta, [], float("inf"),
                    {"attempted_updates": split_step, "successful_updates": split_step, "skipped_updates": 0, "consecutive_skips": 0, "tokens_consumed": cur_b * cfg.block_size},
                    {"train_seconds": 1.25, "eval_seconds": 0.5, "save_seconds": 0.1, "job_seconds": 1.85},
                    "verify-uuid",
                )
                ckpt = load_trusted_training_checkpoint(tmp_path, device)
                verify_resume_compat(ckpt, meta, cfg)
                assert ckpt["timing"]["train_seconds"] == 1.25

                m_b2 = build_model(cfg).to(device)
                m_b2.load_state_dict(ckpt["model"])
                o_b2 = make_optimizer(m_b2, peak_lr, (0.9, 0.95), 0.1, fused=fused)
                o_b2.load_state_dict(ckpt["optimizer"])
                ord_b2, cur_b2 = ckpt["block_order"], int(ckpt["cursor"])
                set_rng_state(ckpt["rng_state"])

                for s in range(ckpt["step"], total_updates):
                    bids = step_bids(ord_b2, cur_b2, s)
                    lr = get_lr(s, total_updates, peak_lr, min_lr, warmup_steps)
                    loss_t, _, applied, _ = run_optimizer_update(m_b2, o_b2, loader, bids, mb, lr, 1.0, use_bf16, device)
                    assert applied
                    cur_b2 += len(bids)
                    losses_b.append(float(loss_t.item()))
                    lrs_b.append(lr)

                loss_diff = max(abs(a - b) for a, b in zip(losses_a, losses_b))
                lr_diff = max(abs(a - b) for a, b in zip(lrs_a, lrs_b))
                param_diff = max((pa - pb).abs().max().item() for pa, pb in zip(m_a.parameters(), m_b2.parameters()))
                assert cur_a == cur_b2 and lr_diff == 0.0
                assert loss_diff <= loss_tol, f"{name}: loss_diff={loss_diff} > {loss_tol}"
                assert param_diff <= param_tol, f"{name}: param_diff={param_diff} > {param_tol}"
                print(f"  PASS [{name}]: loss_diff={loss_diff:.2e} | param_diff={param_diff:.2e}")
    finally:
        loader.close()


def run_verify(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_name, cfg, expected_params, data_dir = resolve_config_and_data(args)
    print(f"=== Stage 6G Verification Gates ({cfg_name}, {expected_params:,} params, device={device}) ===")
    verify_dataset_manifest(data_dir, check_eos_counts=True)
    print("[Gate 0] PASS: dataset manifest, binary SHA-256, tokenizer, offsets & EOS counts verified.")

    loader = BlockBatchLoader(data_dir / "train.bin", cfg.block_size, device, mode="memmap")
    try:
        seed_all(42)
        model = build_model(cfg).to(device)
        rows = np.stack([
            loader.mm[bid * cfg.block_size : bid * cfg.block_size + cfg.block_size + 1].astype(np.int64)
            for bid in (0, 10)
        ])
        t_gpu = torch.from_numpy(rows).to(device)
        x, y = t_gpu[:, :-1], t_gpu[:, 1:]
        assert not y.is_contiguous()
        _, loss = model(x, y)
        assert torch.isfinite(loss)
        print(f"[Gate 1] PASS: params={model.count_parameters():,} | non-contiguous y loss={loss.item():.4f}")

        model.eval()
        with torch.inference_mode():
            cut = cfg.block_size - 40
            x_mod = x.clone()
            x_mod[:, cut:] = (x_mod[:, cut:] + 7) % cfg.vocab_size
            l1, _ = model(x)
            l2, _ = model(x_mod)
            max_diff = (l1[:, :cut, :] - l2[:, :cut, :]).abs().max().item()
        assert max_diff == 0.0
        print(f"[Gate 2] PASS: causal invariance max_diff={max_diff}")

        model.train()
        opt = make_optimizer(model, lr=3e-3, betas=(0.9, 0.95), weight_decay=0.0)
        bids = np.array([0, 1, 2, 3])
        xb, yb = loader.get_batch(bids)
        model.eval()
        with torch.inference_mode():
            _, start_loss = model(xb, yb)
        model.train()
        for _ in range(200):
            _, gn, applied, _ = run_optimizer_update(model, opt, loader, bids, 4, 3e-3, 1.0, False, device)
            assert applied and torch.isfinite(gn)
        model.eval()
        with torch.inference_mode():
            _, end_loss = model(xb, yb)
        assert end_loss.item() < 0.25 * start_loss.item()
        print(f"[Gate 3] PASS: 1-batch overfit {start_loss.item():.4f} -> {end_loss.item():.4f}")

        model.train()
        r1 = evaluate_bpb(model, data_dir, split="val", batch_size=16, device=device, precision="fp32")
        assert model.training
        r2 = evaluate_bpb(model, data_dir, split="val", batch_size=16, device=device, precision="fp32")
        assert abs(r1["bpb"] - r2["bpb"]) < 1e-6
        print(f"[Gate 4] PASS: deterministic val BPB={r1['bpb']:.6f} | eval={r1['eval_seconds']:.2f}s | bytes={r1['utf8_bytes']:,}")
    finally:
        loader.close()

    print("[Gate 5] Running resume equivalence suite (actual selected config)...")
    verify_resume_suite(data_dir, device, target_cfg=cfg, target_name=cfg_name)
    print("\nALL GATES PASSED.")


def _gather_rng_states(ddp_active: bool, local_rank: int, world_size: int) -> list[dict] | None:
    if not ddp_active:
        return None
    local_rng = get_rng_state(device_idx=local_rank if torch.cuda.is_available() else None)
    all_rng: list[dict | None] = [None] * world_size
    dist.all_gather_object(all_rng, local_rng)
    return all_rng  # type: ignore[return-value]


def run_train(args):
    if (args.resume or args.resume_from) and args.init_from:
        raise ValueError("--resume / --resume-from and --init-from are mutually exclusive.")
    is_resume = bool(args.resume or args.resume_from)

    ddp_active = bool(getattr(args, "ddp", False))
    ddp_rank = 0
    ddp_local_rank = 0
    ddp_world_size = 1
    if ddp_active:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        ddp_rank = dist.get_rank()
        ddp_world_size = dist.get_world_size()
        ddp_local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            torch.cuda.set_device(ddp_local_rank)
            device = f"cuda:{ddp_local_rank}"
        else:
            device = "cpu"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    is_main = (ddp_rank == 0)

    def _log(msg: str):
        if is_main:
            print(msg, flush=True)

    t_session_start = time.perf_counter()
    native_bf16, bf16_how = detect_native_bf16()
    if args.precision == "auto":
        if torch.cuda.is_available():
            precision_str = "bf16" if native_bf16 else "fp16"
        else:
            precision_str = "fp32"
    elif args.precision == "bf16":
        if torch.cuda.is_available() and native_bf16:
            precision_str = "bf16"
        else:
            _log(f"Warning: native bf16 unavailable ({bf16_how}); falling back to fp32.")
            precision_str = "fp32"
    elif args.precision == "fp16":
        if torch.cuda.is_available():
            precision_str = "fp16"
        else:
            _log("Warning: CUDA unavailable for fp16; falling back to fp32.")
            precision_str = "fp32"
    else:
        precision_str = "fp32"

    use_bf16 = (precision_str == "bf16")
    use_fp16 = (precision_str == "fp16")
    eff_bf16_resid = bool(args.bf16_resid and use_bf16)
    eval_precision = "bf16" if use_bf16 else "fp32"

    cfg_name, cfg, expected_params, data_dir = resolve_config_and_data(args)
    validate_hyperparams(args, cfg, world_size=ddp_world_size)

    # P0-C/D: Verify full dataset manifest integrity & provenance BEFORE step 0.
    manifest = verify_dataset_manifest(data_dir, check_eos_counts=is_main)
    if int(manifest["vocab_size"]) != cfg.vocab_size:
        raise ValueError(
            f"Config vocab_size ({cfg.vocab_size}) != dataset vocab_size ({manifest['vocab_size']})!"
        )
    tok_path = resolve_tokenizer_path(manifest["tokenizer"])
    tok, tok_sha = verify_tokenizer_file(
        tok_path,
        expected_sha256=manifest["tokenizer_sha256"],
        expected_vocab_size=cfg.vocab_size,
    )
    special_ids = get_special_token_ids(tok)
    eos_id = special_ids["<|eos|>"]
    ban_ids = (special_ids["<|pad|>"], special_ids["<|user|>"], special_ids["<|assistant|>"])

    loader = BlockBatchLoader(data_dir / "train.bin", cfg.block_size, device, mode=args.loader)
    blocks_per_update = args.effective_tokens // cfg.block_size
    full_pass_updates = math.ceil(loader.num_blocks / blocks_per_update)
    total_updates = min(full_pass_updates, args.max_updates) if args.max_updates else full_pass_updates
    if total_updates <= 0:
        raise ValueError("total_updates must be > 0")
    if args.warmup_steps is not None and args.warmup_frac is not None:
        raise ValueError("--warmup-steps and --warmup-frac are mutually exclusive.")
    if args.warmup_steps is not None:
        if args.warmup_steps < 0 or args.warmup_steps > total_updates:
            raise ValueError(f"--warmup-steps ({args.warmup_steps}) must be in [0, {total_updates}].")
        warmup_steps = int(args.warmup_steps)
    elif args.warmup_frac is not None:
        if not (0.0 <= args.warmup_frac <= 1.0):
            raise ValueError(f"--warmup-frac ({args.warmup_frac}) must be in [0.0, 1.0].")
        warmup_steps = int(round(args.warmup_frac * total_updates)) if args.warmup_frac > 0 else 0
    else:
        warmup_steps = max(1, int(0.05 * total_updates))
    if args.min_lr is not None:
        if args.min_lr < 0.0 or args.min_lr > args.lr:
            raise ValueError(f"--min-lr ({args.min_lr}) must be in [0.0, {args.lr}].")
        min_lr = float(args.min_lr)
    else:
        min_lr = args.lr * 0.1

    meta = build_run_meta(
        cfg_name, data_dir, tok_path, tok_sha, special_ids, cfg, loader,
        args, use_bf16, total_updates, warmup_steps, min_lr, blocks_per_update,
        precision_str=precision_str, world_size=ddp_world_size,
    )
    meta["bf16_detection_method"] = bf16_how
    meta["config_hash"] = json_sha256({"config": asdict(cfg), "meta": meta})

    raw_run_id = args.run_id or f"{cfg_name}" + (f"_{args.run_tag}" if args.run_tag else "")
    run_id = validate_run_id(raw_run_id)
    ckpt_dir = Path("checkpoints")
    last_path = ckpt_dir / f"{run_id}_last.pt"
    best_path = ckpt_dir / f"{run_id}_best.pt"
    rec_paths = (ckpt_dir / f"{run_id}_recovery_a.pt", ckpt_dir / f"{run_id}_recovery_b.pt")
    infer_path = ckpt_dir / f"{run_id}_infer.pt"
    exp_dir = Path("experiments") / run_id
    meta["run_id"] = run_id
    metrics_path = exp_dir / "metrics.jsonl"

    if is_main and not is_resume:
        check_artifact_collisions([last_path, best_path, infer_path, *rec_paths], exp_dir, run_id, args.overwrite)
    if ddp_active:
        dist.barrier()

    seed_all(args.seed + ddp_rank)
    raw_model = build_model(cfg).to(device)
    assert raw_model.count_parameters() == expected_params
    scaler = torch.amp.GradScaler("cuda") if use_fp16 else None

    counters = {
        "attempted_updates": 0,
        "successful_updates": 0,
        "skipped_updates": 0,
        "consecutive_skips": 0,
        "tokens_consumed": 0,
    }
    timing = {
        "train_seconds": 0.0,
        "eval_seconds": 0.0,
        "save_seconds": 0.0,
        "job_seconds": 0.0,
    }
    parent_tokens_prior = 0

    run_manifest_path = exp_dir / "run_manifest.json"
    lineage_keys = (
        "parent_checkpoint",
        "parent_checkpoint_sha256",
        "parent_run_id",
        "parent_run_uuid",
        "parent_cumulative_tokens",
    )

    if is_resume:
        expected_run_uuid = None
        if run_manifest_path.is_file():
            rm = json.loads(run_manifest_path.read_text(encoding="utf-8"))
            expected_run_uuid = rm.get("run_uuid")
        if args.resume_from:
            sel_path = Path(args.resume_from)
            if not sel_path.is_file():
                raise FileNotFoundError(f"--resume-from checkpoint does not exist: {sel_path}")
            ckpt = load_trusted_training_checkpoint(sel_path, "cpu")
            verify_resume_compat(ckpt, meta, cfg)
            if expected_run_uuid and str(ckpt.get("run_uuid", "")) != expected_run_uuid:
                raise ValueError(
                    f"--resume-from run_uuid mismatch: checkpoint={ckpt.get('run_uuid')}, manifest={expected_run_uuid}"
                )
            rejected = []
        else:
            candidates = [last_path, rec_paths[0], rec_paths[1]]
            sel_path, ckpt, rejected = discover_best_recovery_checkpoint(
                candidates, meta, cfg, "cpu", expected_run_uuid=expected_run_uuid
            )
        for rp, reason in rejected:
            if reason != "missing":
                _log(f"  [recovery skipped invalid candidate] {rp}: {reason}")
        raw_model.load_state_dict(ckpt["model"])
        train_model = DDP(raw_model, device_ids=[ddp_local_rank]) if (ddp_active and torch.cuda.is_available()) else (DDP(raw_model) if ddp_active else raw_model)
        optimizer = make_optimizer(
            train_model, args.lr, (0.9, 0.95), args.weight_decay,
            fused=args.fused_adamw, pg_weight_decay=args.pg_weight_decay,
        )
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt.get("grad_scaler") is not None:
            scaler.load_state_dict(ckpt["grad_scaler"])
        elif scaler is not None:
            _log("  [warning] Resuming fp16 checkpoint without saved grad_scaler state; using fresh scaler.")
        block_order = ckpt["block_order"]
        cursor = int(ckpt["cursor"])
        start_step = int(ckpt["step"])
        val_history = list(ckpt["val_history"])
        best_val_bpb = float(ckpt["best_val_bpb"])
        raw_v3_best = ckpt.get("best_v3dev_bpb")
        resumed_v3dev_bpb = float(raw_v3_best) if raw_v3_best is not None else float("inf")
        resumed_v3dev_history = list(ckpt.get("v3dev_history") or [])
        counters.update(ckpt["counters"])
        timing.update(ckpt["timing"])
        run_uuid = str(ckpt.get("run_uuid", uuid.uuid4()))
        ckpt_meta = ckpt.get("meta", {})
        for lk in lineage_keys:
            if lk in ckpt_meta:
                meta[lk] = ckpt_meta[lk]
        if run_manifest_path.is_file():
            rm = json.loads(run_manifest_path.read_text(encoding="utf-8"))
            for lk in lineage_keys:
                if lk in rm and lk not in meta:
                    meta[lk] = rm[lk]
        raw_prior = meta.get("parent_cumulative_tokens")
        if meta.get("parent_checkpoint") and meta.get("parent_run_id") == meta.get("model_config_name"):
            meta["parent_run_id"] = checkpoint_run_id({}, Path(meta["parent_checkpoint"]))
        parent_tokens_prior = int(raw_prior) if isinstance(raw_prior, (int, float)) else 0
        rng_by_rank = ckpt.get("rng_state_by_rank")
        if ddp_active and isinstance(rng_by_rank, list) and ddp_rank < len(rng_by_rank):
            set_rng_state(rng_by_rank[ddp_rank], device_idx=ddp_local_rank if torch.cuda.is_available() else None)
        else:
            set_rng_state(ckpt["rng_state"], device_idx=ddp_local_rank if (ddp_active and torch.cuda.is_available()) else None)
        del ckpt
        if is_main:
            exp_dir.mkdir(parents=True, exist_ok=True)
            if not run_manifest_path.is_file():
                rm_new = {"run_id": run_id, "run_uuid": run_uuid, "config_hash": meta["config_hash"]}
                for lk in lineage_keys:
                    if lk in meta:
                        rm_new[lk] = meta[lk]
                run_manifest_path.write_text(json.dumps(rm_new, indent=2), encoding="utf-8")
            reconcile_jsonl_log(metrics_path, start_step)
            # Legacy checkpoint fallback: recover best_v3dev_bpb from reconciled metrics.jsonl if absent in ckpt
            if not math.isfinite(resumed_v3dev_bpb) and metrics_path.is_file():
                for raw_ln in metrics_path.read_text(encoding="utf-8").splitlines():
                    try:
                        rec = json.loads(raw_ln)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("event") == "eval" and "v3_dev_bpb" in rec:
                        vb = float(rec["v3_dev_bpb"])
                        resumed_v3dev_history.append({"step": int(rec["step"]), "bpb": vb})
                        if vb < resumed_v3dev_bpb:
                            resumed_v3dev_bpb = vb

        if start_step >= total_updates:
            if is_main:
                _log(f"Run {run_id} already finished ({start_step}/{total_updates} updates). Finalizing any missing derived artifacts...")
                last_infer_path = (ckpt_dir / f"{run_id}_last_infer.pt") if getattr(args, "export_last_infer", False) else None
                finalize_run_artifacts(
                    run_id, run_uuid, meta, best_path, last_path, infer_path, exp_dir,
                    raw_model, tok, eos_id, ban_ids, device, loader, manifest,
                    counters, timing, val_history, best_val_bpb, 0.0, 0.0, 0, 0.0, force=False,
                    last_infer_path=last_infer_path,
                    best_v3dev_bpb=resumed_v3dev_bpb,
                    v3dev_history=resumed_v3dev_history,
                )
                _log(f"Finalization verified for {run_id} (best_val_bpb={best_val_bpb:.4f}). Zero extra optimizer updates run.")
            loader.close()
            if ddp_active:
                dist.barrier()
                dist.destroy_process_group()
            return
        _log(f"Resumed {run_id} from {sel_path.name} (uuid={run_uuid[:8]}, world={ddp_world_size}) at step {start_step}/{total_updates} (cursor={cursor}/{loader.num_blocks})")
    else:
        if args.init_from:
            parent_path = Path(args.init_from)
            parent_sha = file_sha256(parent_path)
            pckpt = load_trusted_training_checkpoint(parent_path, "cpu")
            verify_init_from_compat(
                pckpt["config"], cfg,
                pckpt.get("meta", {}).get("tokenizer_sha256"), tok_sha,
            )
            raw_model.load_state_dict(pckpt["model"], strict=True)
            p_counters = pckpt.get("counters")
            p_prior = pckpt.get("meta", {}).get("parent_cumulative_tokens", 0)
            if isinstance(p_counters, dict) and "tokens_consumed" in p_counters and p_prior is not None:
                parent_tokens_prior = int(p_counters["tokens_consumed"]) + int(p_prior)
                meta["parent_cumulative_tokens"] = parent_tokens_prior
            else:
                parent_tokens_prior = 0
                meta["parent_cumulative_tokens"] = None
                _log(f"  [warning] Parent checkpoint {parent_path.name} has unknown prior token exposure; recorded as null.")
            meta["parent_checkpoint"] = portable_relpath(parent_path)
            meta["parent_checkpoint_sha256"] = parent_sha
            meta["parent_run_id"] = checkpoint_run_id(pckpt, parent_path)
            meta["parent_run_uuid"] = pckpt.get("run_uuid")
            del pckpt
            _log(
                f"Initialized weights from {parent_path} (sha256={parent_sha[:12]}, "
                f"prior_tokens={meta['parent_cumulative_tokens']}) — fresh optimizer, schedule & dataset cursor."
            )
        train_model = DDP(raw_model, device_ids=[ddp_local_rank]) if (ddp_active and torch.cuda.is_available()) else (DDP(raw_model) if ddp_active else raw_model)
        optimizer = make_optimizer(
            train_model, args.lr, (0.9, 0.95), args.weight_decay,
            fused=args.fused_adamw, pg_weight_decay=args.pg_weight_decay,
        )
        if ddp_active:
            uid_box = [str(uuid.uuid4()) if is_main else None]
            dist.broadcast_object_list(uid_box, src=0)
            run_uuid = str(uid_box[0])
        else:
            run_uuid = str(uuid.uuid4())
        block_order = np.random.default_rng(args.seed).permutation(loader.num_blocks)
        cursor = 0
        start_step = 0
        val_history = []
        best_val_bpb = float("inf")
        resumed_v3dev_bpb = float("inf")
        resumed_v3dev_history = []
        if is_main:
            exp_dir.mkdir(parents=True, exist_ok=True)
            run_manifest = {"run_id": run_id, "run_uuid": run_uuid, "config_hash": meta["config_hash"]}
            for lk in lineage_keys:
                if lk in meta:
                    run_manifest[lk] = meta[lk]
            run_manifest_path.write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
            if metrics_path.exists() and args.overwrite:
                metrics_path.unlink()

    compiled_loss_fn, compile_status = maybe_compile_loss_fn(
        train_model, enabled=args.compile, bf16_resid=eff_bf16_resid, device=device,
        fullgraph=(not ddp_active),
    )
    if args.compile:
        meta["compile_backend"] = compile_status
    use_loss_only = bool(args.loss_only or compiled_loss_fn is not None)

    _log(
        f"=== Starting {run_id} ===\n"
        f"  model     : {cfg_name} ({cfg.n_layer}L / {cfg.n_head}H / {cfg.n_embd}D / ctx={cfg.block_size} / vocab={cfg.vocab_size:,})\n"
        f"  params    : {expected_params:,} (verified exact)\n"
        f"  dataset   : {meta['dataset_version']} ({loader.num_tokens:,} toks, {loader.num_blocks:,} blocks, tail={loader.omitted_tail})\n"
        f"  batch     : eff={args.effective_tokens:,} (mb={args.microbatch}/gpu, world={ddp_world_size}, accum={meta['grad_accum_steps']})\n"
        f"  schedule  : updates={total_updates:,} | lr={args.lr} -> {min_lr} | warmup={warmup_steps}\n"
        f"  runtime   : precision={meta['precision']} | sdpa={meta['use_sdpa']} | fused={args.fused_adamw} | "
        f"pgwd={args.pg_weight_decay} | bf16_resid={eff_bf16_resid} | loss_only={use_loss_only} | "
        f"compile={compile_status} | loader={args.loader} | device={device}\n"
        f"  recovery  : every {args.save_interval_sec}s (rotating _recovery_a/_recovery_b) | telemetry={args.telemetry_sec}s"
    )

    eval_steps = {0, total_updates // 4, total_updates // 2, (3 * total_updates) // 4, total_updates}
    log_every = max(1, min(args.log_every, max(1, total_updates // 10)))
    use_v3_dev = bool(args.eval_v3_dev and "v3_dev" in manifest.get("splits", {}))
    best_v3dev_path = ckpt_dir / f"{run_id}_best_v3dev.pt"
    best_v3dev_bpb = resumed_v3dev_bpb
    v3dev_history: list = resumed_v3dev_history
    if is_resume and use_v3_dev and math.isfinite(best_v3dev_bpb):
        _log(f"  [resume] restored best_v3dev_bpb={best_v3dev_bpb:.4f} ({len(v3dev_history)} history entries)")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(ddp_local_rank if ddp_active else 0)

    session_tokens = 0
    session_train_seconds = 0.0
    last_recovery_time = time.perf_counter()
    last_telemetry_time = 0.0
    rec_idx = 0
    sync_cmd = getattr(args, "sync_cmd", "")

    iv_nll = 0.0
    iv_tokens = 0
    iv_gn_sum = 0.0
    iv_gn_max = 0.0
    iv_clipped = 0
    iv_updates = 0
    iv_skips = 0
    iv_backoffs = 0
    iv_seconds = 0.0

    if start_step == 0:
        if ddp_active:
            dist.barrier()
        if is_main:
            res = evaluate_bpb(raw_model, data_dir, split="val", batch_size=args.eval_batch_size, device=device, precision=eval_precision)
            timing["eval_seconds"] += res["eval_seconds"]
            val_history.append({"step": 0, **res})
            best_val_bpb = res["bpb"]
            _log(f"step     0/{total_updates} | {format_eval_summary(res)}")
            ev_rec = {"event": "eval", "step": 0, "bpb": res["bpb"], "eos_loss": res["eos_loss"], "per_source": res["per_source"]}
        rng_all = _gather_rng_states(ddp_active, ddp_local_rank, ddp_world_size)
        if is_main:
            ts = time.perf_counter()
            save_checkpoint(best_path, raw_model, optimizer, 0, total_updates, block_order, cursor, meta, val_history, best_val_bpb, counters, timing, run_uuid, scaler=scaler, rng_state_by_rank=rng_all, best_v3dev_bpb=best_v3dev_bpb, v3dev_history=v3dev_history)
            timing["save_seconds"] += time.perf_counter() - ts
            if use_v3_dev:
                dres = evaluate_bpb(raw_model, data_dir, split="v3_dev", batch_size=args.eval_batch_size, device=device, precision=eval_precision)
                timing["eval_seconds"] += dres["eval_seconds"]
                v3dev_history.append({"step": 0, **dres})
                best_v3dev_bpb = dres["bpb"]
                _log(f"  -> [v3_dev] {format_eval_summary(dres)}")
                ts = time.perf_counter()
                save_checkpoint(best_v3dev_path, raw_model, optimizer, 0, total_updates, block_order, cursor, meta, val_history, best_val_bpb, counters, timing, run_uuid, scaler=scaler, rng_state_by_rank=rng_all, best_v3dev_bpb=best_v3dev_bpb, v3dev_history=v3dev_history)
                timing["save_seconds"] += time.perf_counter() - ts
                ev_rec["v3_dev_bpb"] = dres["bpb"]
                ev_rec["v3_dev_per_source"] = dres["per_source"]
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(ev_rec) + "\n")
        if ddp_active:
            dist.barrier()

    try:
        for step in range(start_step, total_updates):
            t_step = time.perf_counter()
            lr = get_lr(step, total_updates, args.lr, min_lr, warmup_steps)
            batch_end = min(cursor + blocks_per_update, loader.num_blocks)
            update_bids = block_order[cursor:batch_end]
            scale_pre = float(scaler.get_scale()) if scaler is not None else None

            try:
                loss_t, gn_t, applied, target_count = run_optimizer_update(
                    train_model, optimizer, loader, update_bids, args.microbatch, lr,
                    args.grad_clip, use_bf16, device,
                    bf16_resid=eff_bf16_resid,
                    loss_only=use_loss_only,
                    compiled_loss_fn=compiled_loss_fn,
                    use_fp16=use_fp16,
                    scaler=scaler,
                    ddp_active=ddp_active,
                    ddp_rank=ddp_rank,
                    ddp_world_size=ddp_world_size,
                )
            except torch.OutOfMemoryError:
                raise
            except Exception as exc:
                if compiled_loss_fn is not None:
                    _log(f"  [compile fallback -> eager] {type(exc).__name__}: {str(exc)[:180]}")
                    meta["compile_backend"] = "eager_fallback_runtime_error"
                    meta["compile_fallback_reason"] = f"{type(exc).__name__}: {str(exc)[:180]}"
                    compiled_loss_fn = None
                    optimizer.zero_grad(set_to_none=True)
                    loss_t, gn_t, applied, target_count = run_optimizer_update(
                        train_model, optimizer, loader, update_bids, args.microbatch, lr,
                        args.grad_clip, use_bf16, device,
                        bf16_resid=eff_bf16_resid,
                        loss_only=use_loss_only,
                        compiled_loss_fn=None,
                        use_fp16=use_fp16,
                        scaler=scaler,
                        ddp_active=ddp_active,
                        ddp_rank=ddp_rank,
                        ddp_world_size=ddp_world_size,
                    )
                else:
                    raise

            counters["attempted_updates"] += 1
            cursor = batch_end
            scale_post = float(scaler.get_scale()) if scaler is not None else None
            if scale_pre is not None and scale_post is not None and scale_post < scale_pre:
                iv_backoffs += 1

            if applied:
                counters["successful_updates"] += 1
                counters["consecutive_skips"] = 0
                counters["tokens_consumed"] += target_count
                session_tokens += target_count
                gn_val = float(gn_t.item())
                iv_nll += float(loss_t.item()) * target_count
                iv_tokens += target_count
                iv_gn_sum += gn_val
                iv_gn_max = max(iv_gn_max, gn_val)
                if gn_val > args.grad_clip:
                    iv_clipped += 1
                iv_updates += 1
            else:
                counters["skipped_updates"] += 1
                counters["consecutive_skips"] += 1
                iv_skips += 1
                if counters["consecutive_skips"] >= args.max_consecutive_skips:
                    raise RuntimeError(
                        f"Aborting after {counters['consecutive_skips']} consecutive non-finite/overflow updates."
                    )

            dt_step = time.perf_counter() - t_step
            timing["train_seconds"] += dt_step
            session_train_seconds += dt_step
            iv_seconds += dt_step
            completed = step + 1

            if is_main and args.telemetry_sec > 0 and torch.cuda.is_available() and (time.perf_counter() - last_telemetry_time) >= args.telemetry_sec:
                snap = query_gpu_telemetry()
                last_telemetry_time = time.perf_counter()
                if snap is not None:
                    with open(metrics_path, "a", encoding="utf-8") as mf:
                        mf.write(json.dumps({"event": "telemetry", "step": completed, **snap}) + "\n")

            if is_main and (completed % log_every == 0 or completed in eval_steps):
                mean_loss = iv_nll / max(iv_tokens, 1)
                mean_gn = iv_gn_sum / max(iv_updates, 1)
                clip_frac = iv_clipped / max(iv_updates, 1)
                tps_life = counters["tokens_consumed"] / max(timing["train_seconds"], 1e-6)
                tps_iv = iv_tokens / max(iv_seconds, 1e-6)
                _log(
                    f"step {completed:5d}/{total_updates} | loss={mean_loss:.4f} | "
                    f"gn={mean_gn:.2f} (max={iv_gn_max:.2f}, clip={clip_frac:.0%}) | "
                    f"lr={lr:.2e} | skip={counters['skipped_updates']} | tok/s={tps_iv:,.0f} (avg={tps_life:,.0f}) | train_s={timing['train_seconds']:.1f}s"
                )
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({
                        "event": "train", "step": completed, "mean_loss": mean_loss,
                        "mean_grad_norm": mean_gn, "max_grad_norm": iv_gn_max,
                        "clip_frac": clip_frac, "lr": lr,
                        "skipped_updates": counters["skipped_updates"],
                        "interval_skips": iv_skips,
                        "scaler_scale": scale_post,
                        "scaler_backoffs": iv_backoffs,
                        "tokens_consumed": counters["tokens_consumed"],
                        "cumulative_tokens_all_gens": parent_tokens_prior + counters["tokens_consumed"],
                        "train_seconds": timing["train_seconds"],
                        "interval_tok_per_sec": tps_iv,
                    }) + "\n")
                iv_nll = 0.0
                iv_tokens = 0
                iv_gn_sum = 0.0
                iv_gn_max = 0.0
                iv_clipped = 0
                iv_updates = 0
                iv_skips = 0
                iv_backoffs = 0
                iv_seconds = 0.0

            if completed in eval_steps:
                rng_all = _gather_rng_states(ddp_active, ddp_local_rank, ddp_world_size)
                if is_main:
                    res = evaluate_bpb(raw_model, data_dir, split="val", batch_size=args.eval_batch_size, device=device, precision=eval_precision)
                    timing["eval_seconds"] += res["eval_seconds"]
                    val_history.append({"step": completed, **res})
                    _log(f"  -> {format_eval_summary(res)}")
                    ev_rec = {
                        "event": "eval", "step": completed, "bpb": res["bpb"],
                        "eos_loss": res["eos_loss"], "per_source": res["per_source"],
                    }
                    ts = time.perf_counter()
                    timing["job_seconds"] += time.perf_counter() - t_session_start
                    t_session_start = time.perf_counter()
                    if res["bpb"] < best_val_bpb:
                        best_val_bpb = res["bpb"]
                        save_checkpoint(best_path, raw_model, optimizer, completed, total_updates, block_order, cursor, meta, val_history, best_val_bpb, counters, timing, run_uuid, scaler=scaler, rng_state_by_rank=rng_all, best_v3dev_bpb=best_v3dev_bpb, v3dev_history=v3dev_history)
                    if use_v3_dev:
                        dres = evaluate_bpb(raw_model, data_dir, split="v3_dev", batch_size=args.eval_batch_size, device=device, precision=eval_precision)
                        timing["eval_seconds"] += dres["eval_seconds"]
                        v3dev_history.append({"step": completed, **dres})
                        _log(f"  -> [v3_dev] {format_eval_summary(dres)}")
                        ev_rec["v3_dev_bpb"] = dres["bpb"]
                        ev_rec["v3_dev_per_source"] = dres["per_source"]
                        if dres["bpb"] < best_v3dev_bpb:
                            best_v3dev_bpb = dres["bpb"]
                            save_checkpoint(best_v3dev_path, raw_model, optimizer, completed, total_updates, block_order, cursor, meta, val_history, best_val_bpb, counters, timing, run_uuid, scaler=scaler, rng_state_by_rank=rng_all, best_v3dev_bpb=best_v3dev_bpb, v3dev_history=v3dev_history)
                    if args.save_milestones and completed < total_updates:
                        if getattr(args, "save_milestone_infer_only", False):
                            m_path = ckpt_dir / f"{run_id}_step{completed}_infer.pt"
                            export_inference_checkpoint(
                                {
                                    "model": raw_model.state_dict(),
                                    "config": asdict(cfg),
                                    "meta": meta,
                                    "step": completed,
                                    "best_val_bpb": best_val_bpb,
                                },
                                m_path,
                            )
                            _log(f"  [milestone infer saved -> {m_path.name}]")
                        else:
                            m_path = ckpt_dir / f"{run_id}_step{completed}.pt"
                            save_checkpoint(m_path, raw_model, optimizer, completed, total_updates, block_order, cursor, meta, val_history, best_val_bpb, counters, timing, run_uuid, scaler=scaler, rng_state_by_rank=rng_all, best_v3dev_bpb=best_v3dev_bpb, v3dev_history=v3dev_history)
                            _log(f"  [milestone saved -> {m_path.name}]")
                    save_checkpoint(last_path, raw_model, optimizer, completed, total_updates, block_order, cursor, meta, val_history, best_val_bpb, counters, timing, run_uuid, scaler=scaler, rng_state_by_rank=rng_all, best_v3dev_bpb=best_v3dev_bpb, v3dev_history=v3dev_history)
                    timing["save_seconds"] += time.perf_counter() - ts
                    last_recovery_time = time.perf_counter()
                    with open(metrics_path, "a", encoding="utf-8") as mf:
                        mf.write(json.dumps(ev_rec) + "\n")
                    _run_sync_hook(sync_cmd, last_path, run_id, completed)
                if ddp_active:
                    dist.barrier()
            elif args.save_interval_sec > 0:
                due_local = (time.perf_counter() - last_recovery_time) >= args.save_interval_sec
                if ddp_active:
                    due_box = [bool(due_local) if is_main else False]
                    dist.broadcast_object_list(due_box, src=0)
                    due = bool(due_box[0])
                else:
                    due = due_local
                if due:
                    rng_all = _gather_rng_states(ddp_active, ddp_local_rank, ddp_world_size)
                    if is_main:
                        ts = time.perf_counter()
                        timing["job_seconds"] += time.perf_counter() - t_session_start
                        t_session_start = time.perf_counter()
                        rpath = rec_paths[rec_idx % 2]
                        save_checkpoint(rpath, raw_model, optimizer, completed, total_updates, block_order, cursor, meta, val_history, best_val_bpb, counters, timing, run_uuid, scaler=scaler, rng_state_by_rank=rng_all, best_v3dev_bpb=best_v3dev_bpb, v3dev_history=v3dev_history)
                        save_checkpoint(last_path, raw_model, optimizer, completed, total_updates, block_order, cursor, meta, val_history, best_val_bpb, counters, timing, run_uuid, scaler=scaler, rng_state_by_rank=rng_all, best_v3dev_bpb=best_v3dev_bpb, v3dev_history=v3dev_history)
                        rec_idx += 1
                        timing["save_seconds"] += time.perf_counter() - ts
                        last_recovery_time = time.perf_counter()
                        _log(f"  [recovery saved -> {rpath.name} @ step {completed}]")
                        _run_sync_hook(sync_cmd, last_path, run_id, completed)
                    if ddp_active:
                        dist.barrier()
    finally:
        loader.close()

    timing["job_seconds"] += time.perf_counter() - t_session_start
    life_train_tps = counters["tokens_consumed"] / max(timing["train_seconds"], 1e-6)
    life_e2e_tps = counters["tokens_consumed"] / max(timing["job_seconds"], 1e-6)
    peak_alloc = torch.cuda.max_memory_allocated(ddp_local_rank if ddp_active else 0) / 1e6 if torch.cuda.is_available() else 0.0
    peak_res = torch.cuda.max_memory_reserved(ddp_local_rank if ddp_active else 0) / 1e6 if torch.cuda.is_available() else 0.0

    last_infer_path = (ckpt_dir / f"{run_id}_last_infer.pt") if getattr(args, "export_last_infer", False) else None
    if is_main:
        finalize_run_artifacts(
            run_id, run_uuid, meta, best_path, last_path, infer_path, exp_dir,
            raw_model, tok, eos_id, ban_ids, device, loader, manifest,
            counters, timing, val_history, best_val_bpb, peak_alloc, peak_res,
            session_tokens, session_train_seconds, force=True,
            last_infer_path=last_infer_path,
            best_v3dev_bpb=best_v3dev_bpb,
            v3dev_history=v3dev_history,
        )
        _log("\n=== Training Summary ===")
        _log(f"  run_id          : {run_id} (uuid={run_uuid[:8]}, git={meta['git_commit']}, world={ddp_world_size})")
        _log(f"  best_val_bpb    : {best_val_bpb:.4f}")
        _log(f"  train / eval / save / e2e : {timing['train_seconds']:.1f}s / {timing['eval_seconds']:.1f}s / {timing['save_seconds']:.1f}s / {timing['job_seconds']:.1f}s")
        _log(f"  lifetime tok/s  : train={life_train_tps:,.0f} | e2e={life_e2e_tps:,.0f}")
        _log(f"  peak_vram/gpu   : alloc={peak_alloc:.1f} MB | res={peak_res:.1f} MB")
        _log(f"  updates         : attempted={counters['attempted_updates']}, ok={counters['successful_updates']}, skipped={counters['skipped_updates']}")
        _log(f"  summary         : {exp_dir / 'summary.json'}")
        _log(f"  infer export    : {infer_path} ({infer_path.stat().st_size/1e6:.2f} MB)")

    if ddp_active:
        dist.barrier()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("verify", "train"), default="verify")
    parser.add_argument("--config", type=str, default="", help="Path to configs/*.json architecture config.")
    parser.add_argument("--vocab", choices=("8k", "16k"), default="8k")
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument("--run-id", type=str, default="")
    parser.add_argument("--run-tag", type=str, default="")
    parser.add_argument("--microbatch", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--effective-tokens", type=int, default=4096)
    parser.add_argument("--max-updates", type=int, default=0, help="Optional update cap (0 = full pass).")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=None, help="Optional cosine floor LR (default: 0.1 * --lr).")
    parser.add_argument("--warmup-steps", type=int, default=None, help="Optional explicit warmup steps (default: 5%% of total updates).")
    parser.add_argument("--warmup-frac", type=float, default=None, help="Optional warmup fraction in [0, 1] (mutually exclusive with --warmup-steps).")
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16", "auto"), default="bf16")
    parser.add_argument("--sdpa", action="store_true")
    parser.add_argument("--ddp", action="store_true", help="Enable PyTorch DistributedDataParallel (launch with torchrun).")
    parser.add_argument("--sync-cmd", type=str, default="", help="Optional rank-0 durable checkpoint sync command supporting {ckpt}, {run_id}, {step}.")
    parser.add_argument("--loader", choices=("memmap", "gpu"), default="memmap")
    parser.add_argument("--fused-adamw", action="store_true")
    parser.add_argument("--pg-weight-decay", action="store_true", help="Apply weight decay only to >=2D params (0.0 on 1D norms/biases).")
    parser.add_argument("--bf16-resid", action="store_true", help="Keep Grison V2 residual stream in BF16 under CUDA BF16 autocast (FP32 master weights preserved).")
    parser.add_argument("--loss-only", action="store_true", help="Skip returning full logits during Grison V2 training forward.")
    parser.add_argument("--compile", action="store_true", help="Opt-in torch.compile(inductor, fullgraph=True) with eager fallback if Triton unavailable.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--save-interval-sec", type=int, default=600)
    parser.add_argument("--telemetry-sec", type=int, default=30, help="GPU telemetry polling interval (0 disables).")
    parser.add_argument("--max-consecutive-skips", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-from", type=str, default="", help="Explicit recovery checkpoint path.")
    parser.add_argument("--init-from", type=str, default="", help="Continued-pretraining weights path (fresh optimizer/schedule).")
    parser.add_argument("--eval-v3-dev", action="store_true", help="Also evaluate v3_dev at milestones and save _best_v3dev.pt.")
    parser.add_argument("--save-milestones", action="store_true", help="Save intermediate milestone checkpoints at 25/50/75%%.")
    parser.add_argument("--save-milestone-infer-only", action="store_true", help="Save lightweight *_infer.pt milestones instead of full training checkpoints.")
    parser.add_argument("--export-last-infer", action="store_true", help="Also export *_last_infer.pt from the final step checkpoint.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.mode == "verify":
        run_verify(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
