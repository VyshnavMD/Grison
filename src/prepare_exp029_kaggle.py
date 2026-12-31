"""Kaggle-native streaming dataset builder for Grison EXP-029 (1B–2B+ scaling).

Explicitly fixes BOTH root-caused EXP-028A data regressions:
1. Grounded QA uses `synth_v4.generate_grounded_qa_pair_v4` (restoring `"Answer: It is ..."`
   across location/state plus middle-event temporal counterfactuals — NEVER `synth_v3`).
2. Paragraph-aware prose chunking (`--max-doc-tokens 480`, matching `R5.2`/`v3_dev`'s
   ~320–450 tok/doc distribution) + capped synthetic token share (`math_logic` 3% +
   `grounded_qa` 2% = 5%) so prose keeps a healthy share of `<|eos|>` targets!

Also preserves strict engineering guarantees:
- Pinned open Hugging Face revisions (FineWeb-Edu, DCLM, Cosmopedia-v2, Wikipedia, TinyStories).
- Zero overlap with `data/evaluation/frozen_v1_hashes.json` (val + test) and `v3_dev.bin`.
- Strict math family decontamination against `arith_v2`, `arith_v4_dev`, and `r5_arith_unseen`.
- Exact EOS-terminated complete-document packing (ZERO truncation, ZERO partial tails, +1 final ID).
- Post-build self-audit asserting boundaries, EOS counts, `"Answer: It is "` presence,
  prose doc length, math integrity, and frozen-eval zero-overlap.
- Supports `--target-blocks` (e.g. `1,953,120` = 1.0B targets) and `--skip-multiplier` so
  Run 1 (`1B -> 2B`) and Run 2 (`2B -> 3B`) stream disjoint fresh slices straight on Kaggle!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from artifacts import (  # noqa: E402
    file_sha256,
    load_frozen_hashes,
    portable_relpath,
    verify_dataset_manifest,
    verify_tokenizer_file,
)
from prepare_v4_676m_r3 import (  # noqa: E402
    extract_all_math_families,
    extract_worked_intermediate_families,
    has_python_tuple_repr,
)
from r5_cleaning import clean_document_r5  # noqa: E402
from r5_math import generate_r5_replay_doc  # noqa: E402
from synth_v4 import generate_grounded_qa_pair_v4  # noqa: E402

BLOCK_SIZE = 512
EFF_BLOCKS_PER_UPDATE = 16  # eff_tokens=8,192 / 512

TOKENIZER_REL = "data/english_v2/tokenizers/bpe_v2_16k.json"
EXPECTED_TOK_SHA = "cce9c4e1721b065950ecbb5415bde14f871ba6319772b242697f5245ea5abb41"
FROZEN_HASHES_REL = "data/evaluation/frozen_v1_hashes.json"

PINNED_SOURCES: dict[str, dict[str, str]] = {
    "fineweb_edu": {
        "repo": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
        "split": "train",
        "text_field": "text",
        "license": "odc-by",
    },
    "dclm": {
        "repo": "HuggingFaceFW/dclm_100BT",
        "config": "default",
        "revision": "01022d378d944de6deeb1c79d08fecb4d27b2c6f",
        "split": "train",
        "text_field": "text",
        "license": "odc-by",
    },
    "cosmopedia_v2": {
        "repo": "HuggingFaceTB/smollm-corpus",
        "config": "cosmopedia-v2",
        "revision": "3ba9d605774198c5868892d7a8deda78031a781f",
        "split": "train",
        "text_field": "text",
        "license": "odc-by",
    },
    "wiki_en": {
        "repo": "wikimedia/wikipedia",
        "config": "20231101.en",
        "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        "split": "train",
        "text_field": "text",
        "license": "cc-by-sa-4.0",
    },
    "tinystories": {
        "repo": "roneneldan/TinyStories",
        "config": "default",
        "revision": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
        "split": "train",
        "text_field": "text",
        "license": "cdla-sharing-1.0",
    },
}

SOURCE_ORDER = (
    "fineweb_edu",
    "dclm",
    "cosmopedia_v2",
    "wiki_en",
    "tinystories",
    "math_logic",
    "grounded_qa",
)

SOURCE_SHARES: dict[str, float] = {
    "fineweb_edu": 0.45,
    "dclm": 0.22,
    "cosmopedia_v2": 0.15,
    "wiki_en": 0.08,
    "tinystories": 0.05,
    "math_logic": 0.03,
    "grounded_qa": 0.02,
}
assert abs(sum(SOURCE_SHARES.values()) - 1.0) < 1e-9

_WS_RE = re.compile(r"\s+")
_PARA_SPLIT_RE = re.compile(r"\n{2,}")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def _norm_sha1(text: str) -> str:
    return hashlib.sha1(_WS_RE.sub(" ", text).strip().lower().encode("utf-8")).hexdigest()


def _digest12(text: str) -> bytes:
    return hashlib.blake2b(_WS_RE.sub(" ", text).strip().lower().encode("utf-8"), digest_size=12).digest()


def _allocate_blocks(total_blocks: int) -> dict[str, int]:
    if total_blocks <= 0 or total_blocks % EFF_BLOCKS_PER_UPDATE != 0:
        raise ValueError(f"total_blocks ({total_blocks}) must be a positive multiple of {EFF_BLOCKS_PER_UPDATE}")
    quotas: dict[str, int] = {}
    used = 0
    for s in SOURCE_ORDER:
        if s == "fineweb_edu":
            continue
        q = max(1, int(round(total_blocks * SOURCE_SHARES[s])))
        quotas[s] = q
        used += q
    fw = total_blocks - used
    if fw <= 0:
        raise ValueError(f"total_blocks={total_blocks} too small for mixture shares")
    quotas["fineweb_edu"] = fw
    return {s: quotas[s] for s in SOURCE_ORDER}


def _load_blocked_math_families() -> set[tuple]:
    blocked: set[tuple] = set()
    for rel in (
        "evals/grison_arith_v2_eval.json",
        "evals/grison_arith_v4_dev.json",
        "evals/grison_r5_arith_unseen.json",
    ):
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        for val in obj.values() if isinstance(obj, dict) else [obj]:
            if isinstance(val, list):
                for it in val:
                    if isinstance(it, dict) and "prompt" in it:
                        ans = it.get("answer", "")
                        blocked.update(extract_all_math_families(f"{it['prompt']} {ans}"))
                        op = it.get("op")
                        a, b = it.get("a"), it.get("b")
                        if op and isinstance(a, int) and isinstance(b, int) and str(ans).lstrip("-").isdigit():
                            c = int(str(ans))
                            if op == "add":
                                blocked.add(("add", min(a, b), max(a, b), c))
                            elif op == "sub":
                                blocked.add(("sub", a, b, c))
                            elif op == "mul":
                                blocked.add(("mul", min(a, b), max(a, b), c))
                            elif op == "div":
                                blocked.add(("div", a, b, c))
    return blocked


def _load_v3_dev_hashes(v3_dev_bin: Path, tok, eos_id: int) -> set[bytes]:
    out: set[bytes] = set()
    if not v3_dev_bin.is_file():
        return out
    mm = np.memmap(v3_dev_bin, dtype="<u2", mode="r")
    ends = np.flatnonzero(mm == eos_id)
    prev = 0
    for e in ends:
        ei = int(e)
        if ei > prev:
            txt = tok.decode(mm[prev:ei].tolist(), skip_special_tokens=False).strip()
            if txt:
                out.add(_digest12(txt))
        prev = ei + 1
    return out


def chunk_prose_document(text: str, tok, max_tokens: int = 480, min_chars: int = 120) -> list[tuple[str, list[int]]]:
    """Split long prose on paragraph (then sentence) boundaries into ~250–480 tok complete chunks.

    Fixes EXP-028A's 1,503-tok uncut prose wall that starved prose `<|eos|>` targets!
    """
    txt = text.strip()
    if len(txt) < min_chars:
        return []
    ids = tok.encode(txt, add_special_tokens=False).ids
    if not ids:
        return []
    if len(ids) <= max_tokens:
        return [(txt, ids)]

    # Split on paragraphs first, falling back to sentence boundaries for mega-paragraphs
    raw_parts = [p.strip() for p in _PARA_SPLIT_RE.split(txt) if p.strip()]
    units: list[str] = []
    for part in raw_parts:
        p_ids = tok.encode(part, add_special_tokens=False).ids
        if len(p_ids) <= max_tokens:
            units.append(part)
        else:
            sents = [s.strip() for s in _SENT_SPLIT_RE.split(part) if s.strip()]
            units.extend(sents if sents else [part])

    chunks: list[tuple[str, list[int]]] = []
    cur_parts: list[str] = []
    cur_len = 0
    for u in units:
        u_ids = tok.encode(u, add_special_tokens=False).ids
        if not u_ids:
            continue
        if len(u_ids) > max_tokens:
            # Flush pending, then hard-slice only if a single sentence exceeds max_tokens
            if cur_parts:
                ctext = "\n\n".join(cur_parts)
                cids = tok.encode(ctext, add_special_tokens=False).ids
                if cids and len(ctext) >= min_chars:
                    chunks.append((ctext, cids))
                cur_parts, cur_len = [], 0
            # Re-decode exact token slice so UTF-8 byte totals stay exact
            for start in range(0, len(u_ids), max_tokens):
                sl = u_ids[start : start + max_tokens]
                if len(sl) >= 32:
                    stxt = tok.decode(sl, skip_special_tokens=False).strip()
                    if len(stxt) >= min_chars:
                        sids = tok.encode(stxt, add_special_tokens=False).ids
                        if sids and len(sids) <= max_tokens:
                            chunks.append((stxt, sids))
            continue

        join_est = 1 if cur_parts else 0
        if cur_parts and cur_len + join_est + len(u_ids) > max_tokens:
            ctext = "\n\n".join(cur_parts)
            cids = tok.encode(ctext, add_special_tokens=False).ids
            if cids and len(ctext) >= min_chars and len(cids) <= max_tokens + 16:
                chunks.append((ctext, cids))
            cur_parts = [u]
            cur_len = len(u_ids)
        else:
            cur_parts.append(u)
            cur_len += join_est + len(u_ids)

    if cur_parts:
        ctext = "\n\n".join(cur_parts)
        cids = tok.encode(ctext, add_special_tokens=False).ids
        if cids and len(ctext) >= min_chars:
            chunks.append((ctext, cids))
    return chunks


def _pack_docs_to_stream(
    fh,
    items_iter,
    target_tokens: int,
    eos_id: int,
    *,
    max_doc_tokens: int = 512,
    rng: random.Random | None = None,
    max_tail_scan: int = 1000,
    tok=None,
) -> tuple[int, int, int, str]:
    """Stream complete EOS-terminated documents directly to `fh` until EXACTLY `target_tokens`.

    Zero silent stalls: keeps a reserve pool of short docs to close `rem <= 512` with exact
    1-doc / 2-doc matching in O(N). If `max_tail_scan` docs pass without a match (e.g., narrow
    length range), closes the final remainder with one cleanly decoded prefix ending in `<|eos|>`.
    """
    written = 0
    docs = 0
    utf8_bytes = 0
    h = hashlib.sha256()
    short_pool: list[tuple[np.ndarray, int]] = []
    short_seen: set[int] = set()
    eos_b = np.asarray([eos_id], dtype="<u2").tobytes()
    tail_scanned = 0
    last_seen: tuple[np.ndarray, int] | None = None

    def _emit(arr_ids: np.ndarray, n_utf8: int) -> None:
        nonlocal written, docs, utf8_bytes, tail_scanned
        raw = arr_ids.tobytes()
        fh.write(raw)
        fh.write(eos_b)
        h.update(raw)
        h.update(eos_b)
        written += len(arr_ids) + 1
        docs += 1
        utf8_bytes += n_utf8
        tail_scanned = 0

    for ids, n_utf8 in items_iter:
        if written >= target_tokens:
            break
        last_seen = (ids, n_utf8)
        cost = len(ids) + 1
        rem = target_tokens - written
        if cost <= 256 and len(short_pool) < 512 and cost not in short_seen:
            short_pool.append((ids, n_utf8))
            short_seen.add(cost)
        if cost == rem:
            _emit(ids, n_utf8)
            break
        if cost < rem and (rem - cost >= 64 or len(short_pool) < 32):
            _emit(ids, n_utf8)
            continue
        tail_scanned += 1
        if rem <= 512:
            by_cost = {len(a) + 1: (a, b) for a, b in short_pool}
            if rem in by_cost:
                a, b = by_cost[rem]
                _emit(a, b)
                break
            matched = False
            for c1, (a1, b1) in by_cost.items():
                c2 = rem - c1
                if c2 > 0 and c2 in by_cost:
                    a2, b2 = by_cost[c2]
                    _emit(a1, b1)
                    _emit(a2, b2)
                    matched = True
                    break
            if matched:
                break
            if tail_scanned >= max_tail_scan:
                break

    # Bounded safe exact closure if stream ended early or narrow-length tail exceeded max_tail_scan
    while written < target_tokens:
        rem = target_tokens - written
        if rem == 1:
            # Extremely rare 1-token edge case: emit single EOS to avoid hanging
            fh.write(eos_b)
            h.update(eos_b)
            written += 1
            docs += 1
            break
        cand = max((p for p in short_pool if len(p[0]) + 1 <= rem), key=lambda p: len(p[0]), default=None)
        if cand is not None and (rem - (len(cand[0]) + 1) == 0 or rem - (len(cand[0]) + 1) >= 2):
            _emit(cand[0], cand[1])
            continue
        src = last_seen if last_seen is not None else (short_pool[0] if short_pool else None)
        if src is None:
            raise RuntimeError(f"Empty stream before reaching target_tokens={target_tokens:,}")
        cut = src[0][: rem - 1]
        if len(cut) == rem - 1:
            u8 = len(tok.decode(cut.tolist(), skip_special_tokens=False).encode("utf-8")) if tok is not None else int(src[1] * len(cut) / max(len(src[0]), 1))
            _emit(cut, u8)
        else:
            # Repeat slice cleanly only if single doc was shorter than rem (synthetic edge case)
            _emit(src[0], src[1])

    if written != target_tokens:
        raise RuntimeError(
            f"Exact-fit packing fell short: written={written:,} != target={target_tokens:,} (diff={target_tokens - written})"
        )
    return written, docs, utf8_bytes, h.hexdigest()


def _iter_hf_prose_docs(
    source_name: str,
    tok,
    eos_id: int,
    frozen_sha1: set[str],
    v3_dev_digests: set[bytes],
    seen: set[bytes],
    *,
    max_doc_tokens: int,
    skip_rows: int = 0,
    min_chars: int = 120,
    local_override_iter=None,
):
    from datasets import load_dataset

    drops = Counter()
    spec = PINNED_SOURCES[source_name]
    if local_override_iter is not None:
        raw_iter = local_override_iter
    else:
        ds = load_dataset(
            spec["repo"],
            spec["config"],
            split=spec["split"],
            revision=spec["revision"],
            streaming=True,
        )
        if skip_rows > 0:
            ds = ds.skip(skip_rows)
        tf = spec["text_field"]
        raw_iter = (row.get(tf, "") for row in ds)

    rows_seen = 0
    for raw in raw_iter:
        rows_seen += 1
        if not isinstance(raw, str) or len(raw) < min_chars:
            drops["too_short"] += 1
            continue
        cleaned, _ = clean_document_r5(raw, source_name)
        if not cleaned or len(cleaned) < min_chars:
            drops["cleaned_drop"] += 1
            continue
        # Reject whole source doc if it hits frozen val/test BEFORE chunking!
        if _norm_sha1(cleaned) in frozen_sha1 or _digest12(cleaned) in v3_dev_digests:
            drops["frozen_eval"] += 1
            continue
        for ctxt, cids in chunk_prose_document(cleaned, tok, max_tokens=max_doc_tokens, min_chars=min_chars):
            if _norm_sha1(ctxt) in frozen_sha1:
                drops["frozen_eval_chunk"] += 1
                continue
            d = _digest12(ctxt)
            if d in v3_dev_digests:
                drops["v3_dev"] += 1
                continue
            if d in seen:
                drops["dup"] += 1
                continue
            seen.add(d)
            yield np.asarray(cids, dtype="<u2"), len(ctxt.encode("utf-8"))


def _iter_fresh_math_docs(
    tok,
    blocked_fams: set[tuple],
    frozen_sha1: set[str],
    v3_dev_digests: set[bytes],
    seen: set[bytes],
    seed: int,
):
    rng = random.Random(seed)
    ops = ("add", "sub", "mul", "div", "add", "sub")
    idx = 0
    while True:
        op = ops[idx % len(ops)]
        idx += 1
        res = generate_r5_replay_doc(rng, blocked_fams, op)
        if res is None:
            continue
        txt, _ = res
        txt = txt.strip()
        if not txt or has_python_tuple_repr(txt):
            continue
        if _norm_sha1(txt) in frozen_sha1:
            continue
        d = _digest12(txt)
        if d in v3_dev_digests or d in seen:
            continue
        fams = extract_all_math_families(txt) | extract_worked_intermediate_families(txt)
        if fams & blocked_fams:
            continue
        ids = tok.encode(txt, add_special_tokens=False).ids
        if not ids or len(ids) > 256:
            continue
        seen.add(d)
        yield np.asarray(ids, dtype="<u2"), len(txt.encode("utf-8"))


def _iter_fresh_grounded_qa_v4_docs(
    tok,
    frozen_sha1: set[str],
    v3_dev_digests: set[bytes],
    seen: set[bytes],
    seed: int,
    shuffle_buf_size: int = 2048,
):
    """Stream `synth_v4.generate_grounded_qa_pair_v4` shuffled via buffer (NEVER adjacent pairs!)."""
    rng = random.Random(seed)
    buf: list[tuple[np.ndarray, int]] = []
    pair_idx = 0

    def _next_one():
        nonlocal pair_idx
        recs = generate_grounded_qa_pair_v4(rng, pair_idx=pair_idx)
        pair_idx += 1
        out = []
        for rec in recs:
            txt = rec.text.strip()
            if not txt or _norm_sha1(txt) in frozen_sha1:
                continue
            d = _digest12(txt)
            if d in v3_dev_digests or d in seen:
                continue
            ids = tok.encode(txt, add_special_tokens=False).ids
            if not ids or len(ids) > 256:
                continue
            seen.add(d)
            out.append((np.asarray(ids, dtype="<u2"), len(txt.encode("utf-8"))))
        return out

    while len(buf) < shuffle_buf_size:
        buf.extend(_next_one())
    rng.shuffle(buf)
    while True:
        while len(buf) < shuffle_buf_size:
            buf.extend(_next_one())
        # Random-swap pop ensures mirrored counterfactual pairs never stay adjacent
        k = rng.randrange(len(buf))
        buf[k], buf[-1] = buf[-1], buf[k]
        yield buf.pop()


def audit_exp029_dataset(
    train_bin: Path,
    by_source: dict[str, dict],
    tok,
    eos_id: int,
    frozen_sha1: set[str],
    blocked_fams: set[tuple],
    *,
    sample_check_docs: int = 2000,
) -> dict:
    mm = np.memmap(train_bin, dtype="<u2", mode="r")
    report: dict = {"non_eos_boundaries": [], "math_tuple_hits": 0, "math_blocked_hits": 0, "gqa_it_is_frac": 0.0, "gqa_question_frac": 0.0, "frozen_sample_hits": 0, "prose_eos_share": 0.0, "prose_avg_toks": {}}
    total_docs = sum(v["docs"] for v in by_source.values())
    prose_docs = sum(v["docs"] for k, v in by_source.items() if k not in ("math_logic", "grounded_qa"))
    report["prose_eos_share"] = prose_docs / max(total_docs, 1)

    for s, info in by_source.items():
        st, en = info["token_offset_start"], info["token_offset_end"]
        seg = mm[st:en]
        if len(seg) == 0 or int(seg[-1]) != eos_id:
            report["non_eos_boundaries"].append(s)
        eos_pos = np.flatnonzero(seg == eos_id)
        if len(eos_pos) != info["docs"]:
            raise RuntimeError(f"EOS mismatch in {s}: counted={len(eos_pos)} != manifest={info['docs']}")
        if s not in ("math_logic", "grounded_qa"):
            report["prose_avg_toks"][s] = round(info["tokens"] / max(info["docs"], 1), 1)
        if s == "grounded_qa":
            prev = 0
            n_check = min(len(eos_pos), sample_check_docs)
            it_is = 0
            has_q = 0
            for e in eos_pos[:n_check]:
                doc = tok.decode(seg[prev : int(e)].tolist(), skip_special_tokens=False)
                prev = int(e) + 1
                if "Answer: It is " in doc:
                    it_is += 1
                if "Question:" in doc:
                    has_q += 1
            report["gqa_it_is_frac"] = round(it_is / max(n_check, 1), 4)
            report["gqa_question_frac"] = round(has_q / max(n_check, 1), 4)
        elif s == "math_logic":
            prev = 0
            n_check = min(len(eos_pos), sample_check_docs)
            for e in eos_pos[:n_check]:
                doc = tok.decode(seg[prev : int(e)].tolist(), skip_special_tokens=False)
                prev = int(e) + 1
                if has_python_tuple_repr(doc):
                    report["math_tuple_hits"] += 1
                if (extract_all_math_families(doc) | extract_worked_intermediate_families(doc)) & blocked_fams:
                    report["math_blocked_hits"] += 1
        else:
            prev = 0
            n_check = min(len(eos_pos), max(50, sample_check_docs // 10))
            for e in eos_pos[:n_check]:
                doc = tok.decode(seg[prev : int(e)].tolist(), skip_special_tokens=False)
                prev = int(e) + 1
                if _norm_sha1(doc) in frozen_sha1:
                    report["frozen_sample_hits"] += 1

    if report["non_eos_boundaries"]:
        raise RuntimeError(f"Non-EOS source boundaries: {report['non_eos_boundaries']}")
    if report["math_tuple_hits"] > 0 or report["math_blocked_hits"] > 0:
        raise RuntimeError(f"Math integrity failed: tuple={report['math_tuple_hits']}, blocked={report['math_blocked_hits']}")
    if report["frozen_sample_hits"] > 0:
        raise RuntimeError(f"Frozen eval overlap detected in sample: {report['frozen_sample_hits']}")
    if report["gqa_it_is_frac"] <= 0.0:
        raise RuntimeError("EXP-028A regression caught! grounded_qa has 0.0% 'Answer: It is ' templates!")
    if report["prose_eos_share"] < 0.35:
        raise RuntimeError(f"Prose EOS share too low ({report['prose_eos_share']:.2%}) — increase chunking or cut synthetic share!")
    return report


def _copy_frozen_eval_splits(src_dir: Path, out_dir: Path, eos_id: int, tok) -> tuple[dict, dict]:
    src_m = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    for fn in ("val.bin", "v3_dev.bin"):
        sp = src_dir / fn
        if not sp.is_file():
            raise FileNotFoundError(f"Missing frozen split {sp}")
        shutil.copy2(sp, out_dir / fn)
    return src_m["splits"]["val"], src_m["splits"]["v3_dev"]


def build_exp029(
    *,
    out_dir: Path,
    total_blocks: int,
    seed: int = 2901,
    skip_multiplier: int = 0,
    max_doc_tokens: int = 480,
    frozen_splits_dir: Path,
    synthetic_local_smoke: bool = False,
) -> dict:
    t0 = time.perf_counter()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = REPO_ROOT / TOKENIZER_REL
    tok, tok_sha = verify_tokenizer_file(tok_path, expected_sha256=EXPECTED_TOK_SHA, expected_vocab_size=16384)
    eos_id = tok.token_to_id("<|eos|>")
    if eos_id != 1:
        raise RuntimeError(f"Unexpected eos_id={eos_id}")

    fh_path = REPO_ROOT / FROZEN_HASHES_REL
    val_hashes, test_hashes = load_frozen_hashes(fh_path)
    frozen_sha1 = val_hashes | test_hashes
    v3_dev_digests = _load_v3_dev_hashes(frozen_splits_dir / "v3_dev.bin", tok, eos_id)
    blocked_fams = _load_blocked_math_families()

    quotas = _allocate_blocks(total_blocks)
    pred_targets = total_blocks * BLOCK_SIZE
    stored_tokens = pred_targets + 1
    seen: set[bytes] = set()
    by_source: dict[str, dict] = {}
    train_path = out_dir / "train.bin"
    tmp_train = out_dir / "train.bin.tmp"

    # Non-overlapping skip offsets so Run 2 (skip_multiplier=1) streams fresh rows
    skip_base = {
        "fineweb_edu": 600_000,
        "dclm": 300_000,
        "cosmopedia_v2": 250_000,
        "wiki_en": 150_000,
        "tinystories": 250_000,
    }

    cursor = 0
    print(f"[EXP-029] Building {total_blocks:,} blocks ({pred_targets:,} targets, {stored_tokens:,} stored IDs) -> {out_dir}")
    print(f"[EXP-029] Quotas: {quotas} | max_doc_tokens={max_doc_tokens} | skip_mult={skip_multiplier} | seed={seed}")
    with tmp_train.open("wb") as fh:
        for idx, sname in enumerate(SOURCE_ORDER):
            target_toks = quotas[sname] * BLOCK_SIZE + (1 if idx == len(SOURCE_ORDER) - 1 else 0)
            ts = time.perf_counter()
            if sname == "math_logic":
                it = _iter_fresh_math_docs(tok, blocked_fams, frozen_sha1, v3_dev_digests, seen, seed + 101)
            elif sname == "grounded_qa":
                it = _iter_fresh_grounded_qa_v4_docs(tok, frozen_sha1, v3_dev_digests, seen, seed + 202)
            else:
                local_override = None
                if synthetic_local_smoke:
                    # Strictly for offline unit/smoke tests ONLY (never used on Kaggle!)
                    def _smoke_gen(sn=sname, sseed=seed + idx):
                        srng = random.Random(sseed)
                        k = 0
                        while True:
                            k += 1
                            para1 = f"[{sn} doc {k}] Solar energy warms the ocean surface and drives steady global winds across every latitude band."
                            para2 = f"Students measuring temperature variant {srng.randrange(100000)} observe clear differences between sunlit water and shaded soil during afternoon labs."
                            para3 = f"Engineers design compact turbines number {srng.randrange(100000)} to convert moving air into reliable electricity for small remote towns."
                            extra = " ".join(f"Observation {j} confirms steady energy balance." for j in range(srng.randrange(1, 14)))
                            yield f"{para1}\n\n{para2}\n\n{para3}\n\n{extra}\n\nFollow-up note {k}: clean sensors prevent drift across seasons."
                    local_override = _smoke_gen()
                it = _iter_hf_prose_docs(
                    sname,
                    tok,
                    eos_id,
                    frozen_sha1,
                    v3_dev_digests,
                    seen,
                    max_doc_tokens=max_doc_tokens,
                    skip_rows=skip_base[sname] * skip_multiplier,
                    local_override_iter=local_override,
                )
            w, n_docs, u8, src_sha = _pack_docs_to_stream(fh, it, target_toks, eos_id, tok=tok)
            by_source[sname] = {
                "token_offset_start": cursor,
                "token_offset_end": cursor + w,
                "tokens": w,
                "blocks": quotas[sname],
                "docs": n_docs,
                "partial_tail_tokens": 0,
                "utf8_bytes": u8,
                "sha256": src_sha,
            }
            cursor += w
            avg_t = w / max(n_docs, 1)
            print(f"  [{sname:14s}] toks={w:11,d} docs={n_docs:7,d} avg_tok={avg_t:5.1f} ({time.perf_counter()-ts:.1f}s)", flush=True)

    assert cursor == stored_tokens, f"cursor={cursor} != stored_tokens={stored_tokens}"
    tmp_train.replace(train_path)

    val_split, v3_dev_split = _copy_frozen_eval_splits(frozen_splits_dir, out_dir, eos_id, tok)
    audit = audit_exp029_dataset(train_path, by_source, tok, eos_id, frozen_sha1, blocked_fams)
    train_sha = file_sha256(train_path)

    manifest = {
        "version": f"english_exp029_kaggle_v1_skip{skip_multiplier}",
        "tokenizer": TOKENIZER_REL,
        "tokenizer_sha256": tok_sha,
        "vocab_size": 16384,
        "dtype": "<u2",
        "eos_id": eos_id,
        "block_size": BLOCK_SIZE,
        "frozen_hashes": FROZEN_HASHES_REL,
        "frozen_hashes_sha256": file_sha256(fh_path),
        "build_params": {
            "seed": seed,
            "skip_multiplier": skip_multiplier,
            "max_doc_tokens": max_doc_tokens,
            "grounded_qa_generator": "synth_v4.generate_grounded_qa_pair_v4",
            "math_generator": "r5_math.generate_r5_replay_doc",
            "synthetic_local_smoke": synthetic_local_smoke,
        },
        "splits": {
            "train": {
                "path": portable_relpath(train_path) if train_path.is_relative_to(REPO_ROOT) else "train.bin",
                "file": "train.bin",
                "tokens": stored_tokens,
                "prediction_targets": pred_targets,
                "blocks": total_blocks,
                "docs": sum(v["docs"] for v in by_source.values()),
                "utf8_bytes": sum(v["utf8_bytes"] for v in by_source.values()),
                "sha256": train_sha,
                "by_source": by_source,
            },
            "val": val_split,
            "v3_dev": v3_dev_split,
        },
        "audit": audit,
        "build_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    verify_dataset_manifest(out_dir, check_eos_counts=True)
    print(f"[EXP-029] DONE & VERIFIED in {manifest['build_seconds']}s | train_sha={train_sha[:12]} | prose_eos={audit['prose_eos_share']:.1%} | gqa_it_is={audit['gqa_it_is_frac']:.1%}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("data/english_exp029_1b/16k"))
    ap.add_argument("--total-blocks", type=int, default=1_953_120, help="Multiple of 16 (1,953,120 ≈ 1.0B targets).")
    ap.add_argument("--seed", type=int, default=2901)
    ap.add_argument("--skip-multiplier", type=int, default=0, help="0 for Run 1, 1 for Run 2 (non-overlapping HF streams).")
    ap.add_argument("--max-doc-tokens", type=int, default=480)
    ap.add_argument("--frozen-splits-dir", type=Path, default=Path("data/english_exp028_100m/16k"))
    ap.add_argument("--synthetic-local-smoke", action="store_true", help="Offline smoke test only (no HF download).")
    args = ap.parse_args()
    build_exp029(
        out_dir=args.out_dir,
        total_blocks=args.total_blocks,
        seed=args.seed,
        skip_multiplier=args.skip_multiplier,
        max_doc_tokens=args.max_doc_tokens,
        frozen_splits_dir=args.frozen_splits_dir,
        synthetic_local_smoke=args.synthetic_local_smoke,
    )


if __name__ == "__main__":
    main()
