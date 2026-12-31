"""Shared integrity, hashing, frozen-eval exclusion, and resume-safety helpers.

Used across training, evaluation, inference, tokenizer checks, and data prep
so rules cannot silently drift between scripts.
"""

import hashlib
import json
import re
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig
from model_v2 import GrisonV2, GrisonV2Config

GrisonConfig = GPTConfig | GrisonV2Config
GrisonModel = GPT | GrisonV2


_V1_ALLOWED_KEYS = frozenset({
    "vocab_size",
    "block_size",
    "n_layer",
    "n_head",
    "n_embd",
    "dropout",
    "use_sdpa",
})
_V2_ALLOWED_KEYS = _V1_ALLOWED_KEYS | frozenset({
    "architecture",
    "n_kv_head",
    "intermediate_size",
    "rmsnorm_eps",
    "rope_theta",
    "swiglu_fused",
    "gqa_mode",
})
_CONFIG_META_KEYS = frozenset({"name", "expected_params", "description", "notes"})


def config_from_dict(raw: dict, strict: bool = False) -> GrisonConfig:
    """Instantiate GPTConfig (default legacy V1) or GrisonV2Config from a dict.

    When strict=True (used for user-authored JSON config files), any unexpected
    key raises ValueError so typos like 'rope_thetha' cannot be silently ignored.
    """
    arch = str(raw.get("architecture", "gpt_v1"))
    if arch == "gpt_v1":
        allowed = _V1_ALLOWED_KEYS | ({"architecture"} if "architecture" in raw else set())
        if strict:
            unknown = sorted(set(raw.keys()) - allowed - _CONFIG_META_KEYS)
            if unknown:
                raise ValueError(f"Unexpected config field(s) for gpt_v1: {unknown}")
        filtered = {k: v for k, v in raw.items() if k in _V1_ALLOWED_KEYS}
        return GPTConfig(**filtered)
    if arch == "grison_v2":
        if strict:
            unknown = sorted(set(raw.keys()) - _V2_ALLOWED_KEYS - _CONFIG_META_KEYS)
            if unknown:
                raise ValueError(f"Unexpected config field(s) for grison_v2: {unknown}")
        filtered = {k: v for k, v in raw.items() if k in _V2_ALLOWED_KEYS}
        return GrisonV2Config(**filtered)
    raise ValueError(f"Unsupported architecture: {arch!r}")


def build_model(cfg: GrisonConfig) -> GrisonModel:
    """Construct the matching model implementation for a config object."""
    if isinstance(cfg, GrisonV2Config):
        return GrisonV2(cfg)
    if isinstance(cfg, GPTConfig):
        return GPT(cfg)
    raise TypeError(f"Unsupported config type: {type(cfg).__name__}")


def load_model_config(
    config_path: Path,
    dropout_override: float | None = None,
    sdpa_override: bool | None = None,
    swiglu_fused_override: bool | None = None,
    gqa_mode_override: str | None = None,
) -> tuple[str, GrisonConfig, int]:
    """Load validated JSON architecture config and verify exact parameter count."""
    p = Path(config_path)
    if not p.is_file():
        raise FileNotFoundError(f"Model config not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    name = str(raw["name"])
    expected_params = int(raw["expected_params"])
    arch = str(raw.get("architecture", "gpt_v1"))
    if dropout_override is not None:
        raw["dropout"] = float(dropout_override)
    if sdpa_override is not None:
        raw["use_sdpa"] = bool(sdpa_override)
    if arch == "grison_v2":
        if swiglu_fused_override is not None:
            raw["swiglu_fused"] = bool(swiglu_fused_override)
        if gqa_mode_override is not None:
            raw["gqa_mode"] = str(gqa_mode_override)
    cfg = config_from_dict(raw, strict=True)
    actual_params = build_model(cfg).count_parameters()
    if actual_params != expected_params:
        raise ValueError(
            f"Config {name!r} parameter mismatch: expected {expected_params:,}, got {actual_params:,}"
        )
    return name, cfg, expected_params

CHECKPOINT_FORMAT_VERSION = 2
SAMPLER_VERSION = "shuffled_nonoverlapping_blocks_v1"
SCHEDULE_VERSION = "linear_warmup_cosine_endpoint_v1"
DEFAULT_SPECIAL_TOKENS = ("<|pad|>", "<|eos|>", "<|user|>", "<|assistant|>")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def validate_run_id(run_id: str) -> str:
    """Restrict run IDs to simple portable safe identifiers."""
    if not _RUN_ID_RE.match(run_id):
        raise ValueError(
            f"Invalid run_id {run_id!r}. Use 1-64 chars matching [A-Za-z0-9_-] starting with alnum."
        )
    return run_id


def verify_dataset_manifest(
    data_dir: Path,
    check_eos_counts: bool = True,
    splits: list[str] | None = None,
) -> dict:
    """Strictly verify dataset binaries, hashes, dtype, offsets, tokenizer & EOS counts."""
    d = Path(data_dir)
    manifest_path = d / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    vocab_size = int(manifest["vocab_size"])
    eos_id = int(manifest["eos_id"])
    dtype_str = manifest.get("dtype", "uint16")
    if dtype_str not in ("uint16", "<u2"):
        raise ValueError(f"Unsupported dataset dtype in manifest: {dtype_str!r}")
    np_dtype = np.dtype("<u2")

    tok_path = resolve_tokenizer_path(manifest["tokenizer"])
    expected_special = manifest.get("special_token_ids") or {"<|eos|>": eos_id}
    verify_tokenizer_file(
        tok_path,
        expected_sha256=manifest["tokenizer_sha256"],
        expected_vocab_size=vocab_size,
        expected_special_ids=expected_special,
    )

    if "tokenizer_membership_sha256" in manifest:
        mem_path = d.parent / "tokenizer_training_membership.jsonl"
        if not mem_path.is_file():
            raise FileNotFoundError(
                f"Manifest declares tokenizer_membership_sha256, but file is missing: {mem_path}"
            )
        actual_mem_sha = file_sha256(mem_path)
        if actual_mem_sha != manifest["tokenizer_membership_sha256"]:
            raise ValueError(
                f"Tokenizer membership SHA-256 mismatch: expected {manifest['tokenizer_membership_sha256']}, got {actual_mem_sha}"
            )

    if "frozen_hashes_sha256" in manifest and "frozen_hashes" in manifest:
        fh_path = Path(str(manifest["frozen_hashes"]).replace("\\", "/"))
        if not fh_path.is_file():
            raise FileNotFoundError(f"Manifest declares frozen_hashes_sha256, but file is missing: {fh_path}")
        actual_fh_sha = file_sha256(fh_path)
        if actual_fh_sha != manifest["frozen_hashes_sha256"]:
            raise ValueError(
                f"Frozen evaluation registry SHA-256 mismatch: expected {manifest['frozen_hashes_sha256']}, got {actual_fh_sha}"
            )

    splits = list(splits) if splits is not None else (["train", "val"] + (["v3_dev"] if "v3_dev" in manifest["splits"] else []))
    for split_name in splits:
        sm = manifest["splits"][split_name]
        bin_path = d / f"{split_name}.bin"
        if not bin_path.is_file():
            raise FileNotFoundError(f"Missing split binary: {bin_path}")
        if "sha256" in sm:
            actual_sha = file_sha256(bin_path)
            if actual_sha != sm["sha256"]:
                raise ValueError(
                    f"Corrupted binary detected for {bin_path}: expected sha256 {sm['sha256']}, got {actual_sha}"
                )
        expected_tokens = int(sm["tokens"])
        if expected_tokens <= 0:
            raise ValueError(f"Split {split_name} has non-positive token count: {expected_tokens}")
        actual_bytes = bin_path.stat().st_size
        if actual_bytes != expected_tokens * 2:
            raise ValueError(
                f"Binary byte-size mismatch for {bin_path}: expected {expected_tokens * 2}, got {actual_bytes}"
            )
        mm = np.memmap(bin_path, dtype=np_dtype, mode="r")
        try:
            if int(mm.max()) >= vocab_size:
                raise ValueError(f"Out-of-range token ID >= {vocab_size} in {bin_path}")
            # Verify contiguous source offsets cover [0, expected_tokens).
            cursor = 0
            for src_name, src_m in sm["by_source"].items():
                s0, s1 = int(src_m["token_offset_start"]), int(src_m["token_offset_end"])
                if s0 != cursor or s1 - s0 != int(src_m["tokens"]):
                    raise ValueError(f"Invalid source offset for {split_name}/{src_name}: [{s0}, {s1})")
                if check_eos_counts:
                    eos_cnt = int((mm[s0:s1] == eos_id).sum())
                    if eos_cnt != int(src_m["docs"]):
                        raise ValueError(
                            f"EOS count mismatch for {split_name}/{src_name}: expected {src_m['docs']}, got {eos_cnt}"
                        )
                cursor = s1
            if cursor != expected_tokens:
                raise ValueError(f"Source offsets end at {cursor}, expected {expected_tokens} in {split_name}")
        finally:
            if getattr(mm, "_mmap", None) is not None:
                mm._mmap.close()
    return manifest


def reconcile_jsonl_log(metrics_path: Path, max_step: int) -> None:
    """Keep only log entries with step <= max_step so crash retries stay duplicate-free."""
    p = Path(metrics_path)
    if not p.is_file():
        return
    kept = []
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # drop partial trailing write from interrupted process
        if int(rec.get("step", -1)) <= max_step:
            kept.append(json.dumps(rec))
    tmp = p.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    tmp.replace(p)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_sha256(obj: dict) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def portable_relpath(path: Path, base: Path | None = None) -> str:
    """Return a POSIX-style relative path suitable for Windows and Linux/Kaggle."""
    p = Path(path)
    if base is not None:
        try:
            return p.resolve().relative_to(Path(base).resolve()).as_posix()
        except ValueError:
            pass
    try:
        return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def doc_hash(text: str) -> str:
    """Canonical normalized SHA-1 fingerprint for deduplication & frozen eval checks."""
    norm = " ".join(text.split()).lower()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def load_frozen_hashes(path: Path) -> tuple[set[str], set[str]]:
    """Load frozen validation and test document hashes; fail loudly if absent/invalid."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"Required frozen evaluation hash file is missing: {p}. "
            "Refusing to proceed without held-out contamination protection."
        )
    data = json.loads(p.read_text(encoding="utf-8"))
    if "val_hashes" not in data or "test_hashes" not in data:
        raise ValueError(f"Invalid frozen hash file schema: {p}")
    val_hashes = set(data["val_hashes"])
    test_hashes = set(data["test_hashes"])
    if not val_hashes or not test_hashes:
        raise ValueError(f"Frozen hash sets must be non-empty: {p}")
    if not val_hashes.isdisjoint(test_hashes):
        raise ValueError(f"Frozen val and test hash sets overlap in: {p}")
    return val_hashes, test_hashes


def filter_candidate_doc(
    text: str,
    frozen_val: set[str],
    frozen_test: set[str],
    seen_hashes: set[str],
    min_chars: int = 100,
    special_markers: Iterable[str] = DEFAULT_SPECIAL_TOKENS,
) -> tuple[bool, str | None, str]:
    """Shared document acceptance gate for tokenizer fitting, pretraining, and SFT.

    Returns (accepted, normalized_sha1_or_None, reason).
    """
    cleaned = (text or "").strip()
    if len(cleaned) < min_chars:
        return False, None, "short"
    if any(m in cleaned for m in special_markers):
        return False, None, "special_marker"
    h = doc_hash(cleaned)
    if h in frozen_val:
        return False, h, "frozen_val"
    if h in frozen_test:
        return False, h, "frozen_test"
    if h in seen_hashes:
        return False, h, "exact_dup"
    return True, h, "ok"


def verify_tokenizer_file(
    path: Path,
    expected_sha256: str | None = None,
    expected_vocab_size: int | None = None,
    expected_special_ids: dict[str, int] | None = None,
) -> tuple[Tokenizer, str]:
    """Load tokenizer and strictly verify file SHA-256, vocab size, and special token IDs."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {p}")
    actual_sha = file_sha256(p)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"Tokenizer SHA-256 mismatch for {p}: expected {expected_sha256}, got {actual_sha}"
        )
    tok = Tokenizer.from_file(str(p))
    if expected_vocab_size is not None and tok.get_vocab_size() != expected_vocab_size:
        raise ValueError(
            f"Tokenizer vocab size mismatch for {p}: expected {expected_vocab_size}, "
            f"got {tok.get_vocab_size()}"
        )
    if expected_special_ids is not None:
        for token_str, expected_id in expected_special_ids.items():
            actual_id = tok.token_to_id(token_str)
            if actual_id != expected_id:
                raise ValueError(
                    f"Special token mismatch for {token_str!r} in {p}: "
                    f"expected {expected_id}, got {actual_id}"
                )
    return tok, actual_sha


def resolve_tokenizer_path(raw_path: str) -> Path:
    """Resolve Windows- or POSIX-style relative tokenizer path cleanly on any OS."""
    normalized = raw_path.replace("\\", "/")
    p = Path(normalized)
    if p.is_file():
        return p
    # Also try basename inside data/ as fallback for moved manifests? No: fail loudly.
    raise FileNotFoundError(f"Tokenizer path from metadata not found: {raw_path!r}")


def get_special_token_ids(tok: Tokenizer, tokens: Iterable[str] = DEFAULT_SPECIAL_TOKENS) -> dict[str, int]:
    ids = {}
    for t in tokens:
        tid = tok.token_to_id(t)
        if tid is None:
            raise ValueError(f"Missing required special token {t!r} in tokenizer.")
        ids[t] = int(tid)
    return ids


REQUIRED_RESUME_META_KEYS = (
    "model_config_name",
    "dataset_version",
    "manifest_sha256",
    "train_bin_sha256",
    "val_bin_sha256",
    "tokenizer_sha256",
    "vocab_size",
    "special_token_ids",
    "block_size",
    "effective_tokens",
    "microbatch",
    "grad_accum_steps",
    "precision",
    "use_sdpa",
    "optimizer_type",
    "betas",
    "weight_decay",
    "grad_clip",
    "peak_lr",
    "min_lr",
    "warmup_steps",
    "total_updates",
    "schedule_version",
    "num_blocks",
    "sampler_version",
    "seed",
)


REQUIRED_RESUME_META_KEYS_V2 = (
    "architecture",
    "n_kv_head",
    "intermediate_size",
    "rmsnorm_eps",
    "rope_theta",
    "swiglu_fused",
    "gqa_mode",
)


def verify_resume_compat(ckpt: dict, expected_meta: dict, expected_cfg) -> None:
    """Strictly reject any incompatible exact-resume attempt with explicit exceptions."""
    fmt_ver = ckpt.get("checkpoint_format_version")
    if fmt_ver != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format version: expected {CHECKPOINT_FORMAT_VERSION}, got {fmt_ver!r}. "
            "Legacy checkpoints cannot be exact-resumed safely; start a new run instead."
        )

    expected_cfg_dict = asdict(expected_cfg) if hasattr(expected_cfg, "__dataclass_fields__") else dict(expected_cfg)
    if ckpt.get("config") != expected_cfg_dict:
        raise ValueError(
            f"Model config mismatch on resume:\n  ckpt    : {ckpt.get('config')}\n  expected: {expected_cfg_dict}"
        )

    ckpt_meta = ckpt.get("meta")
    if not isinstance(ckpt_meta, dict):
        raise ValueError("Checkpoint is missing 'meta' dict.")

    for key in REQUIRED_RESUME_META_KEYS:
        if key not in ckpt_meta:
            raise ValueError(f"Checkpoint metadata missing required resume key: {key!r}")
        if key not in expected_meta:
            raise ValueError(f"Expected metadata missing required resume key: {key!r}")
        if ckpt_meta[key] != expected_meta[key]:
            raise ValueError(
                f"Resume mismatch on {key!r}: checkpoint={ckpt_meta[key]!r}, requested={expected_meta[key]!r}"
            )

    if getattr(expected_cfg, "architecture", "gpt_v1") == "grison_v2":
        for key in REQUIRED_RESUME_META_KEYS_V2:
            if key not in ckpt_meta:
                raise ValueError(f"V2 checkpoint metadata missing required resume key: {key!r}")
            if key not in expected_meta:
                raise ValueError(f"V2 expected metadata missing required resume key: {key!r}")
            if ckpt_meta[key] != expected_meta[key]:
                raise ValueError(
                    f"V2 resume mismatch on {key!r}: checkpoint={ckpt_meta[key]!r}, requested={expected_meta[key]!r}"
                )

    total_updates = int(expected_meta["total_updates"])
    if int(ckpt.get("total_updates", -1)) != total_updates:
        raise ValueError(
            f"Resume mismatch on total_updates: checkpoint={ckpt.get('total_updates')}, expected={total_updates}"
        )

    completed_updates = int(ckpt.get("step", -1))
    if not (0 <= completed_updates <= total_updates):
        raise ValueError(
            f"Invalid completed update count in checkpoint: step={completed_updates}, total_updates={total_updates}"
        )

    num_blocks = int(expected_meta["num_blocks"])
    block_order = ckpt.get("block_order")
    if block_order is None or len(block_order) != num_blocks:
        raise ValueError(
            f"Invalid block_order length: expected {num_blocks}, got {None if block_order is None else len(block_order)}"
        )
    # Validate valid permutation of [0, num_blocks).
    arr = np.asarray(block_order)
    if arr.ndim != 1 or int(arr.min()) != 0 or int(arr.max()) != num_blocks - 1 or len(np.unique(arr)) != num_blocks:
        raise ValueError("Checkpoint block_order is not a valid permutation of [0, num_blocks).")

    cursor = int(ckpt.get("cursor", -1))
    if not (0 <= cursor <= num_blocks):
        raise ValueError(f"Invalid cursor in checkpoint: cursor={cursor}, num_blocks={num_blocks}")

    blocks_per_update = int(expected_meta["effective_tokens"]) // int(expected_meta["block_size"])
    expected_cursor = min(completed_updates * blocks_per_update, num_blocks)
    if cursor != expected_cursor:
        raise ValueError(
            f"Checkpoint cursor {cursor} disagrees with completed_updates={completed_updates} "
            f"(expected cursor={expected_cursor} at blocks_per_update={blocks_per_update})."
        )


def export_inference_checkpoint(train_ckpt: dict, out_path: Path) -> None:
    """Save a lightweight weights-only checkpoint without optimizer/RNG/block_order state."""
    src_meta = train_ckpt["meta"]
    infer_meta = {
        "tokenizer": src_meta["tokenizer"],
        "tokenizer_sha256": src_meta["tokenizer_sha256"],
        "vocab_size": src_meta["vocab_size"],
        "special_token_ids": src_meta["special_token_ids"],
        "block_size": src_meta["block_size"],
        "dataset_version": src_meta["dataset_version"],
        "git_commit": src_meta.get("git_commit", "unknown"),
    }
    if train_ckpt.get("config", {}).get("architecture") == "grison_v2":
        for k in ("architecture", "n_kv_head", "intermediate_size", "rmsnorm_eps", "rope_theta", "swiglu_fused", "gqa_mode", "dropout"):
            if k in src_meta:
                infer_meta[k] = src_meta[k]
    payload = {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "checkpoint_kind": "inference",
        "model": train_ckpt["model"],
        "config": train_ckpt["config"],
        "step": train_ckpt.get("step"),
        "best_val_bpb": train_ckpt.get("best_val_bpb"),
        "meta": infer_meta,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)


def load_inference_checkpoint(ckpt_path: Path, device: str) -> tuple[dict, GrisonConfig, GrisonModel]:
    """Load an inference-only checkpoint strictly with weights_only=True (no unsafe fallback)."""
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    ckpt = torch.load(p, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict) or "model" not in ckpt or "config" not in ckpt:
        raise ValueError(f"Invalid inference checkpoint structure: {p}")
    if ckpt.get("checkpoint_kind") not in (None, "inference"):
        raise ValueError(
            f"Expected inference-only checkpoint in {p}, got kind={ckpt.get('checkpoint_kind')!r}. "
            "Use load_trusted_training_checkpoint() explicitly for full training checkpoints."
        )
    cfg = config_from_dict(ckpt["config"])
    model = build_model(cfg).to(device)
    state = ckpt["model"]
    expected_keys = set(model.state_dict().keys())
    actual_keys = set(state.keys())
    if expected_keys != actual_keys:
        raise ValueError(
            f"State dict key mismatch in {p}: missing={sorted(expected_keys - actual_keys)}, "
            f"extra={sorted(actual_keys - expected_keys)}"
        )
    model.load_state_dict(state, strict=True)
    model.eval()
    return ckpt, cfg, model


def load_trusted_training_checkpoint(ckpt_path: Path, device: str) -> dict:
    """Explicitly load a local trusted training checkpoint (may contain RNG/numpy state)."""
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Training checkpoint not found: {p}")
    ckpt = torch.load(p, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt or "config" not in ckpt:
        raise ValueError(f"Invalid training checkpoint structure: {p}")
    return ckpt


def verify_init_from_compat(parent_cfg_dict: dict, target_cfg: GrisonConfig, parent_tok_sha: str | None, current_tok_sha: str) -> None:
    """Strictly verify --init-from architecture & tokenizer compatibility."""
    p_arch = str(parent_cfg_dict.get("architecture", "gpt_v1"))
    t_arch = str(getattr(target_cfg, "architecture", "gpt_v1"))
    if p_arch != t_arch:
        raise ValueError(
            f"--init-from architecture mismatch: parent={p_arch!r}, target={t_arch!r}"
        )
    common_fields = ("vocab_size", "block_size", "n_layer", "n_head", "n_embd")
    for field in common_fields:
        if int(parent_cfg_dict[field]) != int(getattr(target_cfg, field)):
            raise ValueError(
                f"--init-from architecture mismatch on {field}: parent={parent_cfg_dict[field]}, target={getattr(target_cfg, field)}"
            )
    if t_arch == "grison_v2":
        v2_fields = ("n_kv_head", "intermediate_size", "rmsnorm_eps", "rope_theta", "swiglu_fused")
        for field in v2_fields:
            if field not in parent_cfg_dict:
                raise ValueError(f"--init-from parent V2 config missing required field {field!r}")
            pv = parent_cfg_dict[field]
            tv = getattr(target_cfg, field)
            if isinstance(tv, float):
                if abs(float(pv) - float(tv)) > 1e-12:
                    raise ValueError(f"--init-from V2 mismatch on {field}: parent={pv!r}, target={tv!r}")
            elif pv != tv:
                raise ValueError(f"--init-from V2 mismatch on {field}: parent={pv!r}, target={tv!r}")
    if parent_tok_sha != current_tok_sha:
        raise ValueError(
            f"--init-from tokenizer SHA-256 mismatch: parent={parent_tok_sha}, current={current_tok_sha}"
        )


def discover_best_recovery_checkpoint(
    candidates: list[Path],
    expected_meta: dict,
    expected_cfg,
    device: str,
    expected_run_uuid: str | None = None,
) -> tuple[Path, dict, list[tuple[str, str]]]:
    """Validate candidate checkpoints on CPU and load only the winning recovery point to device.

    When expected_run_uuid is supplied (from run_manifest.json), any candidate belonging
    to a different run generation is rejected even if it has a higher step count.
    """
    valid: list[tuple[int, int, Path]] = []
    rejected: list[tuple[str, str]] = []
    uuids_by_path: dict[Path, str] = {}

    for cand in candidates:
        if not cand.is_file():
            rejected.append((str(cand), "missing"))
            continue
        try:
            ckpt = load_trusted_training_checkpoint(cand, "cpu")
            verify_resume_compat(ckpt, expected_meta, expected_cfg)
            if "optimizer" not in ckpt or "rng_state" not in ckpt or "timing" not in ckpt or "counters" not in ckpt:
                raise ValueError("Missing optimizer/rng_state/timing/counters in candidate checkpoint.")
            ruuid = str(ckpt.get("run_uuid", ""))
            if not ruuid:
                raise ValueError("Missing run_uuid in candidate checkpoint.")
            if expected_run_uuid is not None and ruuid != expected_run_uuid:
                raise ValueError(f"run_uuid mismatch: candidate={ruuid[:8]}, expected={expected_run_uuid[:8]}")
            valid.append((int(ckpt["step"]), int(ckpt["cursor"]), cand))
            uuids_by_path[cand] = ruuid
            del ckpt
        except Exception as e:
            rejected.append((str(cand), f"{type(e).__name__}: {e}"))

    if not valid:
        detail = "; ".join(f"{p} -> {r}" for p, r in rejected) or "no candidates provided"
        raise RuntimeError(f"No valid compatible recovery checkpoint found ({detail})")

    # Pick highest step (and cursor on tie) among matching candidates, then load winner to device.
    valid.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best_step, _, best_path = valid[0]
    best_uuid = uuids_by_path[best_path]
    for st, _, p in valid[1:]:
        if uuids_by_path[p] != best_uuid:
            rejected.append((str(p), f"run_uuid mismatch vs step={best_step} ({best_uuid[:8]})"))
    best_ckpt = load_trusted_training_checkpoint(best_path, device)
    return best_path, best_ckpt, rejected


def query_gpu_telemetry() -> dict | None:
    """Optional lightweight GPU telemetry snapshot via nvidia-smi (zero extra packages)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_event_reasons.active",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if not out:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) < 5:
            return None
        return {
            "temp_c": float(parts[0]) if parts[0] not in ("[N/A]", "") else None,
            "clock_sm_mhz": float(parts[1]) if parts[1] not in ("[N/A]", "") else None,
            "power_w": float(parts[2]) if parts[2] not in ("[N/A]", "") else None,
            "util_gpu_pct": float(parts[3]) if parts[3] not in ("[N/A]", "") else None,
            "throttle_reasons": parts[4],
        }
    except Exception:
        return None
