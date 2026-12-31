"""Versioned, bounded-memory builder for Grison english_v3 (v2 — audit-hardened).

Implements all fixes from docs/ENGLISH_V3_PILOT_AUDIT.md:
- Fact-family isolation loaded from evals/grison_arith_v2_eval.json across ALL
  synthetic generators + independent post-build binary equation scan reporting
  overlaps by source (separating V2/web incidental exposure from V3 synthetic leaks).
- Exact deduplication of math_logic and grounded_qa BEFORE quota accounting.
- O(N) length-bucketed best-fit packer (buckets 1..512, deterministic tie-breaking,
  cross-family shuffling inside buckets).
- Protected spans (math_logic, grounded_qa, squad) aligned at 512-token block
  boundaries with exact-fill buckets and spare reserve: ZERO content cuts AND
  ZERO EOS cuts under shifted (T, T) windows, zero fake EOS/PAD, pure by_source spans.
- Vectorized NumPy MinHash (int64 chunks) + batched SQLite commits + per-stage profiler.
- Independent per-source RNG streams (same seed -> identical unrelated sources).
- Stratified fixed v3_dev split using actual encoded-ID budgets per source, registered
  directly inside manifest.json["splits"]["v3_dev"] for src/eval_bpb.py compatibility.
- Disk-backed uint16 spooling (no duplicate Python list[int] copies in RAM).
- DCLM fasttext_score band logging, Simple Wiki "List of" stub rejection, tighter
  Cosmopedia "course unit" cap (<=2%), SQuAD title-stratified grouping (<=2 Qs/passage).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import sqlite3
import struct
import time
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from datasets import load_dataset

from artifacts import (
    doc_hash,
    file_sha256,
    get_special_token_ids,
    load_frozen_hashes,
    portable_relpath,
    verify_tokenizer_file,
    verify_dataset_manifest,
)
from synth_v3 import (
    FactKey,
    build_arithmetic_eval_v2,
    extract_equations_from_text,
    generate_grounded_qa_pair,
    generate_math_record,
)

V3_SOURCES = {
    "math_logic": {"share": 0.05, "license": "local-generated", "protected": True},
    "grounded_qa": {"share": 0.02, "license": "local-generated", "protected": True},
    "squad": {
        "repo": "rajpurkar/squad",
        "config": "plain_text",
        "revision": "7b6d24c440a36b6815f21b70d25016731768db1f",
        "license": "cc-by-sa-4.0",
        "share": 0.01,
        "protected": True,
    },
    "v2_replay": {"share": 0.05, "license": "v2-source-terms", "protected": False},
    "fineweb-edu": {
        "repo": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
        "license": "odc-by",
        "share": 0.33,
        "protected": False,
    },
    "dclm": {
        "repo": "HuggingFaceFW/dclm_100BT",
        "config": "default",
        "revision": "01022d378d944de6deeb1c79d08fecb4d27b2c6f",
        "license": "odc-by",
        "share": 0.22,
        "protected": False,
    },
    "simple_wiki": {
        "repo": "wikimedia/wikipedia",
        "config": "20231101.simple",
        "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        "license": "cc-by-sa-3.0, gfdl",
        "share": 0.12,
        "protected": False,
    },
    "cosmopedia-v2": {
        "repo": "HuggingFaceTB/smollm-corpus",
        "config": "cosmopedia-v2",
        "revision": "3ba9d605774198c5868892d7a8deda78031a781f",
        "license": "odc-by",
        "share": 0.10,
        "protected": False,
    },
    "tinystories": {
        "repo": "roneneldan/TinyStories",
        "config": "default",
        "revision": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
        "license": "cdla-sharing-1.0",
        "share": 0.10,
        "protected": False,
    },
}

TOKENIZER_PATH = Path("data/english_v2/tokenizers/bpe_v2_16k.json")
TOKENIZER_SHA256 = "cce9c4e1721b065950ecbb5415bde14f871ba6319772b242697f5245ea5abb41"
V2_DATA_DIR = Path("data/english_v2/16k")
FROZEN_HASHES_PATH = Path("data/evaluation/frozen_v1_hashes.json")
ARITH_EVAL_V2_PATH = Path("evals/grison_arith_v2_eval.json")
EVAL_FILES = (
    Path("evals/grison_eval_v1_dev.json"),
    Path("evals/grison_eval_v2_dev.json"),
    Path("evals/grison_eval_v2_1_dev.json"),
)

_CHAT_MARKERS = ("<|pad|>", "<|eos|>", "<|user|>", "<|assistant|>")
_BOILERPLATE_RE = re.compile(
    r"(all rights reserved|privacy policy|terms of (use|service)|cookie policy|"
    r"subscribe to our newsletter|click here to|sign up for|follow us on|"
    r"copyright \d{4}|©\s*\d{4}|accept cookies|javascript is required|"
    r"table of contents|advertisement)",
    re.IGNORECASE,
)
_WIKI_TAIL_RE = re.compile(
    r"\n+(references|see also|external links|other websites|further reading|sources)\s*\n",
    re.IGNORECASE,
)
_LIST_LINE_RE = re.compile(r"^\s*(\d+[.)]|[-*•])\s+")
_NUM_PERM = 64
_BANDS = 16
_ROWS = 4
_M_PRIME = (1 << 31) - 1


def _source_rng(seed: int, source: str) -> random.Random:
    """Independent per-source deterministic RNG stream."""
    h = hashlib.sha256(f"{seed}:{source}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(h[:8], "little"))


def _init_minhash_np(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    a = np.asarray([rng.randint(1, _M_PRIME - 1) for _ in range(_NUM_PERM)], dtype=np.int64)[:, None]
    b = np.asarray([rng.randint(0, _M_PRIME - 1) for _ in range(_NUM_PERM)], dtype=np.int64)[:, None]
    return a, b


_MH_A_NP, _MH_B_NP = _init_minhash_np(42)


def word_shingles_np(text: str, k: int = 5, max_shingles: int = 512) -> np.ndarray:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < k:
        return np.empty(0, dtype=np.uint32)
    vals = sorted({
        struct.unpack("<I", hashlib.blake2b(" ".join(words[i : i + k]).encode("utf-8"), digest_size=4).digest())[0] % _M_PRIME
        for i in range(min(len(words) - k + 1, 2048))
    })
    return np.asarray(vals[:max_shingles], dtype=np.uint32)


def minhash_signature_np(shingles: np.ndarray) -> np.ndarray:
    """Vectorized NumPy int64 MinHash signature (64 perms)."""
    if shingles.size == 0:
        return np.empty(0, dtype=np.int64)
    s = shingles.astype(np.int64)[None, :]
    hashes = (_MH_A_NP * s + _MH_B_NP) % _M_PRIME
    return hashes.min(axis=1)


def jaccard_sorted_np(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    inter = np.intersect1d(a, b, assume_unique=True).size
    union = a.size + b.size - inter
    return inter / float(max(union, 1))


def registrable_domain(url: str | None) -> str | None:
    if not url:
        return None
    try:
        host = urllib.parse.urlparse(url).netloc.lower().split(":")[0]
        parts = host.split(".")
        return ".".join(parts[-2:]) if len(parts) >= 2 else host
    except Exception:
        return None


def strip_boilerplate_paragraphs(text: str, source: str) -> tuple[str, int]:
    cleaned = text.replace("\r\n", "\n").strip()
    if source == "dclm":
        cleaned = html.unescape(cleaned)
    if source == "simple_wiki":
        m = _WIKI_TAIL_RE.search(cleaned)
        if m:
            cleaned = cleaned[: m.start()].strip()

    paras = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    kept = []
    removed = 0
    for p in paras:
        if len(p) < 220 and _BOILERPLATE_RE.search(p):
            removed += 1
            continue
        if source in ("fineweb-edu", "dclm") and len(p) > 40 and p.count("|") >= 5 and len(p) < 300:
            removed += 1
            continue
        kept.append(p)
    return "\n\n".join(kept).strip(), removed


def load_eval_prompt_hashes() -> set[str]:
    hashes: set[str] = set()
    for ep in EVAL_FILES:
        if ep.is_file():
            for it in json.loads(ep.read_text(encoding="utf-8")):
                p = str(it.get("prompt", "")).strip()
                if p:
                    hashes.add(doc_hash(p))
    return hashes


def load_reserved_arith_families(eval_path: Path = ARITH_EVAL_V2_PATH) -> tuple[list[dict], set[FactKey]]:
    if eval_path.is_file():
        items = json.loads(eval_path.read_text(encoding="utf-8"))
        fams = {(str(it["family_key"][0]), int(it["family_key"][1]), int(it["family_key"][2]), int(it["family_key"][3])) for it in items}
        return items, fams
    return build_arithmetic_eval_v2(500)


def safe_prefix(ids, tok, limit):
    """Discard a partial UTF-8 code point at a byte-BPE truncation."""
    prefix = ids[:limit]
    while prefix and tok.decode(prefix, skip_special_tokens=False).endswith("\ufffd"):
        prefix.pop()
    if not prefix:
        raise ValueError("No complete character fits in the prefix")
    return prefix


def split_prose_units(text: str, tok, min_tokens: int = 128, max_tokens: int = 480, max_parent_tokens: int = 1536) -> list[list[int]]:
    ids = tok.encode(text, add_special_tokens=False).ids
    if len(ids) <= max_tokens:
        return [ids] if ids else []
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    units: list[list[int]] = []
    cur_parts: list[str] = []
    cur_len = 0
    total_kept = 0

    def flush():
        nonlocal cur_parts, cur_len, total_kept
        if not cur_parts:
            return
        c_ids = tok.encode("\n\n".join(cur_parts), add_special_tokens=False).ids
        if c_ids and (len(c_ids) >= min_tokens or not units) and total_kept + len(c_ids) <= max_parent_tokens:
            u = safe_prefix(c_ids, tok, max_tokens)
            units.append(u)
            total_kept += len(u)
        cur_parts = []
        cur_len = 0

    for p in paras:
        if total_kept >= max_parent_tokens:
            break
        p_ids = tok.encode(p, add_special_tokens=False).ids
        if not p_ids:
            continue
        if len(p_ids) > max_tokens:
            flush()
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]
            s_buf: list[str] = []
            s_len = 0
            for s in sents:
                if total_kept >= max_parent_tokens:
                    break
                si = len(tok.encode(s, add_special_tokens=False).ids)
                if s_len + si > max_tokens and s_buf:
                    c_ids = tok.encode(" ".join(s_buf), add_special_tokens=False).ids
                    if len(c_ids) >= min_tokens and total_kept + len(c_ids) <= max_parent_tokens:
                        u = safe_prefix(c_ids, tok, max_tokens)
                        units.append(u)
                        total_kept += len(u)
                    s_buf, s_len = [s], si
                else:
                    s_buf.append(s)
                    s_len += si
            if s_buf and total_kept < max_parent_tokens:
                c_ids = tok.encode(" ".join(s_buf), add_special_tokens=False).ids
                if len(c_ids) >= min_tokens and total_kept + len(c_ids) <= max_parent_tokens:
                    u = safe_prefix(c_ids, tok, max_tokens)
                    units.append(u)
                    total_kept += len(u)
            continue
        if cur_len + len(p_ids) + 1 > max_tokens and cur_parts:
            flush()
        cur_parts.append(p)
        cur_len += len(p_ids) + 1
    flush()
    return units


def bucket_best_fit_pack(
    lengths: list[int],
    block_size: int = 512,
    initial_offset: int = 0,
    align_exact_blocks: bool = False,
    seed: int = 42,
    target_blocks: int | None = None,
) -> tuple[list[int], dict]:
    """O(N) length-bucketed best-fit packer over unit lengths (each INCLUDING EOS).

    When align_exact_blocks=True (used for protected spans math_logic, grounded_qa,
    and squad starting on a block boundary), ONLY emits completely filled blocks
    with zero content cuts and zero EOS cuts; any leftover unplaceable units are
    dropped cleanly into `unpacked` (no fake EOS/PAD).
    """
    rng = random.Random(seed)
    buckets: dict[int, list[int]] = defaultdict(list)
    long_indices: list[int] = []
    for i, L in enumerate(lengths):
        if L <= 0:
            raise ValueError("Nonpositive record length")
        if L <= block_size:
            buckets[L].append(i)
        else:
            long_indices.append(i)

    # Shuffle same-length records across families/topics for deterministic diversity
    for b_list in buckets.values():
        rng.shuffle(b_list)

    # Bounded subset sum with deterministic backtracking.
    if align_exact_blocks:
        if initial_offset % block_size != 0:
            raise ValueError(f"Protected span must start at block boundary, got offset {initial_offset}")
        ordered: list[int] = []
        # Each bit is an attainable sum. Binary bundles bound the number
        # of copies of a length without searching subsets of all records.
        goal = 1 << block_size
        limit = 2 * goal - 1
        filled = 0
        while target_blocks is None or filled < target_blocks:
            sizes = [n for n, ids in buckets.items() if ids]
            rng.shuffle(sizes)
            reachable = 1
            history = []
            # Try one of each size first to keep different examples together.
            bundles = []
            for n in sizes:
                remaining = min(len(buckets[n]), block_size // n)
                power = 1
                while remaining:
                    count = min(power, remaining)
                    bundles.append((power, n, count))
                    remaining -= count
                    power *= 2
            bundles.sort(key=lambda b: b[0])
            for _, n, count in bundles:
                updated = (reachable | (reachable << (n * count))) & limit
                if updated != reachable:
                    history.append((reachable, n, count))
                    reachable = updated
                if reachable & goal:
                    break
            if not reachable & goal:
                break
            need = block_size
            block = []
            for prior, n, count in reversed(history):
                if not prior & (1 << need):
                    block.extend(buckets[n].pop() for _ in range(count))
                    need -= n * count
            if need:
                raise RuntimeError("Failed to reconstruct reachable block")
            rng.shuffle(block)
            ordered.extend(block)
            filled += 1
        if target_blocks is not None and filled != target_blocks:
            raise ValueError(f"Only filled {filled}/{target_blocks} protected blocks. Increase spare pool.")
        unpacked = len(lengths) - len(ordered)
        audit = _measure_shifted_cuts([lengths[i] for i in ordered], block_size, initial_offset)
        audit["unpacked_spare"] = unpacked
        audit["blocks_filled"] = filled
        return ordered, audit

    # General prose O(N) bucket best-fit
    raw_audit = _measure_shifted_cuts(lengths, block_size, initial_offset)
    ordered = []
    pos = initial_offset
    nonempty_set = set(buckets.keys())
    while nonempty_set:
        rem = block_size - (pos % block_size)
        if rem == 0:
            rem = block_size
        best_L = None
        for L in range(rem, 0, -1):
            if L in nonempty_set:
                best_L = L
                break
        if best_L is None:
            best_L = min(nonempty_set)
        idx = buckets[best_L].pop()
        if not buckets[best_L]:
            nonempty_set.remove(best_L)
        ordered.append(idx)
        pos += best_L
    ordered.extend(long_indices)
    best_audit = _measure_shifted_cuts([lengths[i] for i in ordered], block_size, initial_offset)
    return ordered, {"raw_concat": raw_audit, "best_fit": best_audit}


def _measure_shifted_cuts(lengths: list[int], block_size: int, initial_offset: int) -> dict:
    """Measure both content-ID cuts and EOS-inclusive cuts under fixed 512-token blocks."""
    p = initial_offset
    short_total = 0
    content_cut = 0
    eos_cut = 0
    for L in lengths:
        if L <= block_size:
            short_total += 1
            b_start = p // block_size
            b_content_end = (p + max(L - 2, 0)) // block_size  # last content token
            b_eos_end = (p + L - 1) // block_size
            if b_start != b_content_end:
                content_cut += 1
            if b_start != b_eos_end:
                eos_cut += 1
        p += L
    return {
        "short_total": short_total,
        "content_cut": content_cut,
        "content_cut_rate": content_cut / max(short_total, 1),
        "eos_cut": eos_cut,
        "eos_cut_rate": eos_cut / max(short_total, 1),
        "end_offset": p,
    }


class DiskDedupIndex:
    """SQLite exact-hash + vectorized MinHash LSH near-duplicate index with batched commits."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA cache_size=-65536")
        self.conn.execute("CREATE TABLE IF NOT EXISTS exact_hashes (h TEXT PRIMARY KEY, source TEXT)")
        self.conn.execute("CREATE TABLE IF NOT EXISTS lsh_bands (band INTEGER, bucket INTEGER, doc_id INTEGER)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_lsh ON lsh_bands(band, bucket)")
        self.conn.execute("CREATE TABLE IF NOT EXISTS shingles (doc_id INTEGER PRIMARY KEY, raw BLOB)")
        self.next_doc_id = 1
        self._pending = 0
        self.t_minhash = 0.0
        self.t_sqlite = 0.0

    def _maybe_commit(self, force: bool = False):
        self._pending += 1
        if force or self._pending >= 250:
            self.conn.commit()
            self._pending = 0

    def has_exact_source(self, h: str) -> str | None:
        t0 = time.perf_counter()
        row = self.conn.execute("SELECT source FROM exact_hashes WHERE h = ?", (h,)).fetchone()
        self.t_sqlite += time.perf_counter() - t0
        return str(row[0]) if row else None

    def add_exact_batch(self, rows: list[tuple[str, str]]) -> None:
        t0 = time.perf_counter()
        self.conn.executemany("INSERT OR IGNORE INTO exact_hashes (h, source) VALUES (?, ?)", rows)
        self.conn.commit()
        self.t_sqlite += time.perf_counter() - t0

    def add_exact(self, h: str, source: str) -> None:
        t0 = time.perf_counter()
        self.conn.execute("INSERT OR IGNORE INTO exact_hashes (h, source) VALUES (?, ?)", (h, source))
        self._maybe_commit()
        self.t_sqlite += time.perf_counter() - t0

    def check_and_add_near(self, text: str, threshold: float = 0.80) -> tuple[bool, float]:
        t0 = time.perf_counter()
        sh = word_shingles_np(text, k=5)
        if sh.size < 12:
            self.t_minhash += time.perf_counter() - t0
            return False, 0.0
        sig = minhash_signature_np(sh)
        self.t_minhash += time.perf_counter() - t0

        t1 = time.perf_counter()
        buckets = []
        cands: set[int] = set()
        for b in range(_BANDS):
            raw_b = sig[b * _ROWS : (b + 1) * _ROWS].tobytes()
            bkt = struct.unpack("<q", hashlib.blake2b(raw_b, digest_size=8).digest())[0]
            buckets.append((b, bkt))
            for (did,) in self.conn.execute(
                "SELECT doc_id FROM lsh_bands WHERE band = ? AND bucket = ? LIMIT 32",
                (b, bkt),
            ):
                cands.add(did)

        max_j = 0.0
        if cands:
            for did in cands:
                row = self.conn.execute("SELECT raw FROM shingles WHERE doc_id = ?", (did,)).fetchone()
                if not row:
                    continue
                other = np.frombuffer(row[0], dtype=np.uint32)
                j = jaccard_sorted_np(sh, other)
                if j > max_j:
                    max_j = j
                if j >= threshold:
                    self.t_sqlite += time.perf_counter() - t1
                    return True, j

        did = self.next_doc_id
        self.next_doc_id += 1
        self.conn.execute("INSERT INTO shingles (doc_id, raw) VALUES (?, ?)", (did, sh.tobytes()))
        self.conn.executemany(
            "INSERT INTO lsh_bands (band, bucket, doc_id) VALUES (?, ?, ?)",
            [(b, bkt, did) for b, bkt in buckets],
        )
        self._maybe_commit()
        self.t_sqlite += time.perf_counter() - t1
        return False, max_j

    def close(self):
        self._maybe_commit(force=True)
        self.conn.close()


class SpoolStore:
    """Disk-backed uint16 unit store so we don't duplicate Python list[int] arrays in RAM."""

    def __init__(self, path: Path):
        self.path = path
        self.fp = open(path, "w+b")
        self.offsets: list[int] = []
        self.lengths: list[int] = []  # INCLUDES trailing EOS
        self.byte_lens: list[int] = []
        self.cur = 0

    def append(self, ids_no_eos: list[int], eos_id: int, utf8_bytes: int) -> None:
        arr = np.empty(len(ids_no_eos) + 1, dtype="<u2")
        arr[:-1] = ids_no_eos
        arr[-1] = eos_id
        self.fp.write(arr.tobytes())
        self.offsets.append(self.cur)
        self.lengths.append(len(arr))
        self.byte_lens.append(utf8_bytes)
        self.cur += len(arr)

    def read_unit(self, idx: int) -> np.ndarray:
        self.fp.seek(self.offsets[idx] * 2)
        return np.frombuffer(self.fp.read(self.lengths[idx] * 2), dtype="<u2")

    def close(self):
        self.fp.close()


def index_v2_train_hashes(v2_dir: Path, tok, eos_id: int, dedup: DiskDedupIndex) -> dict[str, list[str]]:
    manifest = json.loads((v2_dir / "manifest.json").read_text(encoding="utf-8"))
    mm = np.memmap(v2_dir / "train.bin", dtype="<u2", mode="r")
    pool: dict[str, list[str]] = defaultdict(list)
    batch_rows: list[tuple[str, str]] = []
    try:
        for src, sm in manifest["splits"]["train"]["by_source"].items():
            s0, s1 = int(sm["token_offset_start"]), int(sm["token_offset_end"])
            arr = mm[s0:s1]
            eos_pos = np.nonzero(arr == eos_id)[0]
            prev = 0
            for ep in eos_pos:
                txt = tok.decode(arr[prev : int(ep)].tolist(), skip_special_tokens=False)
                prev = int(ep) + 1
                batch_rows.append((doc_hash(txt), f"v2:{src}"))
                pool[src].append(txt)
    finally:
        if getattr(mm, "_mmap", None) is not None:
            mm._mmap.close()
    dedup.add_exact_batch(batch_rows)
    return dict(pool)


def iter_records(fp, count, eos_id):
    """Read exactly one source span in bounded chunks, excluding EOS."""
    tail = []
    while count:
        size = min(count, 65536)
        chunk = np.frombuffer(fp.read(2 * size), dtype="<u2")
        if len(chunk) != size:
            raise ValueError("Truncated source")
        count -= size
        pos = 0
        for end in np.flatnonzero(chunk == eos_id):
            tail.extend(chunk[pos:end].tolist())
            if not tail:
                raise ValueError("Empty document")
            yield tail
            tail = []
            pos = end + 1
        tail.extend(chunk[pos:].tolist())
    if tail:
        raise ValueError("Source does not end with EOS")


def check_budget(by_source, quotas, total_budget):
    for name, goal in quotas.items():
        actual = by_source.get(name, {}).get("tokens", 0)
        if goal and (not actual or abs(actual - goal) * 100 > goal):
            raise ValueError(f"{name}: {actual} IDs outside 1% of {goal}")
    total = sum(v["tokens"] for v in by_source.values())
    if abs(total - total_budget) * 1000 > total_budget:
        raise ValueError(f"{total} IDs outside 0.1% of {total_budget}")


def validate_pilot(folder, tok, quotas, total_budget, reserved):
    """Re-read final bytes, independent of the packer's index and cut counters."""
    manifest = verify_dataset_manifest(folder)
    check_budget(manifest["splits"]["train"]["by_source"], quotas, total_budget)
    dev_hashes = set()
    passages = set()
    for split in ("v3_dev", "train"):
        offset = 0
        with open(folder / f"{split}.bin", "rb") as fp:
            for name, meta in manifest["splits"][split]["by_source"].items():
                protected = V3_SOURCES[name]["protected"]
                if protected and split == "train" and (offset % 512 or meta["tokens"] % 512):
                    raise ValueError(f"Unaligned span: {name}")
                for ids in iter_records(fp, meta["tokens"], manifest["eos_id"]):
                    text = tok.decode(ids, skip_special_tokens=False)
                    if "\ufffd" in text:
                        raise ValueError(f"Invalid UTF-8 in {name} at {offset}")
                    key = doc_hash(text)
                    passage = doc_hash(text.partition("\nQuestion:")[0]) if name == "squad" else None
                    if split == "v3_dev":
                        dev_hashes.add(key)
                        if passage:
                            passages.add(passage)
                    else:
                        if key in dev_hashes or passage in passages:
                            raise ValueError(f"Dev overlap in {name}")
                        if protected and offset // 512 != (offset + len(ids)) // 512:
                            raise ValueError(f"Cut in {name} at {offset}")
                        if reserved.intersection(extract_equations_from_text(text)):
                            raise ValueError(f"Reserved equation in {name}")
                    offset += len(ids) + 1


def build_english_v3_v2(args) -> dict:
    t_total0 = time.perf_counter()
    tok, tok_sha = verify_tokenizer_file(TOKENIZER_PATH, expected_sha256=TOKENIZER_SHA256, expected_vocab_size=16384)
    special_ids = get_special_token_ids(tok)
    eos_id = special_ids["<|eos|>"]
    frozen_val, frozen_test = load_frozen_hashes(FROZEN_HASHES_PATH)
    eval_hashes = load_eval_prompt_hashes()
    arith_items, reserved_fams = load_reserved_arith_families(ARITH_EVAL_V2_PATH)

    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory already non-empty: {out_dir}")
    staging = out_dir.parent / f".{out_dir.name}_staging_{int(time.time())}"
    staging.mkdir(parents=True, exist_ok=True)
    dedup = DiskDedupIndex(staging / "dedup.sqlite")

    total_budget = int(args.total_tokens)
    use_replay = not args.no_replay
    quotas = {s: (0 if (s == "v2_replay" and not use_replay) else int(round(total_budget * cfg["share"]))) for s, cfg in V3_SOURCES.items()}
    if not use_replay:
        extra = int(round(total_budget * V3_SOURCES["v2_replay"]["share"]))
        quotas["fineweb-edu"] += int(round(extra * 0.60))
        quotas["cosmopedia-v2"] += int(round(extra * 0.20))
        quotas["tinystories"] += extra - int(round(extra * 0.60)) - int(round(extra * 0.20))

    fixed_dev_dir = Path(args.fixed_dev_dir) if getattr(args, "fixed_dev_dir", None) else None
    fixed_dev_manifest = None
    fixed_dev_passages: set[str] = set()
    if fixed_dev_dir is not None:
        fixed_dev_manifest = verify_dataset_manifest(fixed_dev_dir)
        if fixed_dev_manifest["tokenizer_sha256"] != tok_sha:
            raise ValueError("Fixed dev tokenizer SHA-256 mismatch")
        if "v3_dev" not in fixed_dev_manifest["splits"]:
            raise ValueError(f"Fixed dev manifest missing splits.v3_dev: {fixed_dev_dir}")
        v3_dev_meta = fixed_dev_manifest["splits"]["v3_dev"]
        v3_dev_bin_path = fixed_dev_dir / "v3_dev.bin"
        if file_sha256(v3_dev_bin_path) != v3_dev_meta["sha256"]:
            raise ValueError(f"Fixed dev v3_dev.bin SHA-256 mismatch: {v3_dev_bin_path}")
        with open(v3_dev_bin_path, "rb") as fdev:
            for dsrc, dmeta in v3_dev_meta["by_source"].items():
                fdev.seek(2 * int(dmeta["token_offset_start"]))
                for rec_ids in iter_records(fdev, int(dmeta["tokens"]), eos_id):
                    txt = tok.decode(rec_ids, skip_special_tokens=False)
                    eval_hashes.add(doc_hash(txt))
                    if dsrc == "squad":
                        fixed_dev_passages.add(doc_hash(txt.partition("\nQuestion:")[0]))

    # Stratified V3 dev encoded-ID budgets per source (~total dev_tokens)
    dev_total = 0 if fixed_dev_dir is not None else int(args.dev_tokens)
    dev_quotas = {
        "fineweb-edu": int(dev_total * 0.30),
        "dclm": int(dev_total * 0.20),
        "simple_wiki": int(dev_total * 0.15),
        "cosmopedia-v2": int(dev_total * 0.10),
        "tinystories": int(dev_total * 0.10),
        "squad": int(dev_total * 0.05),
        "grounded_qa": int(dev_total * 0.05),
        "math_logic": dev_total - sum(int(dev_total * x) for x in (0.30, 0.20, 0.15, 0.10, 0.10, 0.05, 0.05)),
    }

    math_direct_frac = float(getattr(args, "math_direct_frac", 0.70))
    if not (0.0 <= math_direct_frac <= 1.0):
        raise ValueError(f"math_direct_frac must be in [0, 1], got {math_direct_frac}")

    report: dict = {
        "version": "english_v3_fixed",
        "total_target_ids": total_budget,
        "use_replay": use_replay,
        "seed": args.seed,
        "tokenizer_sha256": tok_sha,
        "arith_eval_families": len(reserved_fams),
        "math_direct_frac_target": math_direct_frac,
        "fixed_dev_dir": portable_relpath(fixed_dev_dir) if fixed_dev_dir is not None else None,
        "sources": {},
        "packing_audit": {},
        "timings": {},
        "samples_accepted": {},
        "samples_rejected": {},
        "dclm_score_bands": {},
        "v2_overlap_drops": 0,
    }

    t_v20 = time.perf_counter()
    v2_pool = index_v2_train_hashes(V2_DATA_DIR, tok, eos_id, dedup)
    report["timings"]["index_v2_s"] = round(time.perf_counter() - t_v20, 2)

    spool_dir = staging / "spools"
    spool_dir.mkdir()
    train_spools: dict[str, SpoolStore] = {}
    dev_spools: dict[str, SpoolStore] = {}

    def get_spool(d: dict[str, SpoolStore], name: str, prefix: str) -> SpoolStore:
        if name not in d:
            d[name] = SpoolStore(spool_dir / f"{prefix}_{name}.bin")
        return d[name]

    t_tok = 0.0
    t_net = 0.0
    t_pack = 0.0

    # 1. math_logic (ZERO dup texts, ZERO reserved fact families, 70% direct / 30% worked by token budget)
    rng_m = _source_rng(args.seed, "math_logic")
    sp_m = get_spool(train_spools, "math_logic", "tr")
    sp_md = get_spool(dev_spools, "math_logic", "dv")
    seen_math: set[str] = set()
    direct_mix = [("add_sub", 0.40), ("mul_div", 0.28), ("order_missing", 0.16), ("word_problem", 0.16)]
    worked_mix = [("add_sub", 0.20), ("mul_div", 0.16), ("order_missing", 0.12), ("money_time_units", 0.32), ("word_problem", 0.20)]
    math_target = quotas["math_logic"]
    spare_math = max(4096, int(math_target * 0.25))
    pool_math = math_target + spare_math
    direct_pool_target = int(round(pool_math * math_direct_frac))
    worked_pool_target = pool_math - direct_pool_target
    math_got = 0
    direct_got = 0
    worked_got = 0
    math_dups = 0
    fam_toks: dict[str, int] = defaultdict(int)
    math_samples: list[str] = []
    for style, style_budget, mix in (("direct", direct_pool_target, direct_mix), ("worked", worked_pool_target, worked_mix)):
        for fam, frac in mix:
            fq = int(round(style_budget * frac))
            fg = 0
            attempts = 0
            max_attempts = max(4000, fq * 6)
            while fg < fq and attempts < max_attempts:
                attempts += 1
                rec = generate_math_record(rng_m, fam, split="train", reserved_families=reserved_fams, style=style)
                if rec.text in seen_math:
                    math_dups += 1
                    continue
                seen_math.add(rec.text)
                ts = time.perf_counter()
                ids = tok.encode(rec.text, add_special_tokens=False).ids
                t_tok += time.perf_counter() - ts
                if len(ids) + 1 > 480:
                    continue
                sp_m.append(ids, eos_id, len(rec.text.encode("utf-8")))
                n_tok = len(ids) + 1
                fg += n_tok
                fam_toks[fam] += n_tok
                math_got += n_tok
                if style == "direct":
                    direct_got += n_tok
                else:
                    worked_got += n_tok
                if sum(1 for x in math_samples if x.startswith(f"[{style}:{fam}]")) < 2:
                    math_samples.append(f"[{style}:{fam}] {rec.text}")
    # Dev math probes (eval-reserved families, natural completion) when generating dev split
    md_got = 0
    for it in arith_items[:120]:
        if md_got >= dev_quotas["math_logic"]:
            break
        txt = f"{it['prompt_completion']} {it['answer']}"
        ids = tok.encode(txt, add_special_tokens=False).ids
        sp_md.append(ids, eos_id, len(txt.encode("utf-8")))
        md_got += len(ids) + 1
    report["samples_accepted"]["math_logic"] = math_samples
    report["sources"]["math_logic"] = {
        "target": math_target, "raw_pool_tokens": math_got, "unique_units": len(sp_m.lengths),
        "exact_dups_rejected": math_dups, "by_family": dict(fam_toks),
        "direct_pool_tokens": direct_got, "worked_pool_tokens": worked_got,
        "direct_pool_share": round(direct_got / max(math_got, 1), 4),
    }

    # 2. grounded_qa (counterfactual pairs, ZERO dups, location prepositions, unseen-name dev!)
    rng_g = _source_rng(args.seed, "grounded_qa")
    sp_g = get_spool(train_spools, "grounded_qa", "tr")
    sp_gd = get_spool(dev_spools, "grounded_qa", "dv")
    seen_qa: set[str] = set()
    qa_target = quotas["grounded_qa"]
    spare_qa = max(4096, int(qa_target * 0.35))
    qa_got = 0
    qa_dups = 0
    p_idx = 0
    qa_samples = []
    while qa_got < qa_target + spare_qa and p_idx < (qa_target + spare_qa) * 2:
        pair = generate_grounded_qa_pair(rng_g, split="train", pair_idx=p_idx, reserved_families=reserved_fams)
        p_idx += 1
        if any(r.text in seen_qa for r in pair):
            qa_dups += 1
            continue
        ts = time.perf_counter()
        enc_pair = [(r.text, tok.encode(r.text, add_special_tokens=False).ids) for r in pair]
        t_tok += time.perf_counter() - ts
        if any(len(ids) + 1 > 480 for _, ids in enc_pair):
            continue
        for txt, ids in enc_pair:
            seen_qa.add(txt)
            sp_g.append(ids, eos_id, len(txt.encode("utf-8")))
            qa_got += len(ids) + 1
        if not qa_samples:
            qa_samples = [r.text for r in pair]
    gd_got = 0
    dp_idx = 0
    while gd_got < dev_quotas["grounded_qa"]:
        pair = generate_grounded_qa_pair(rng_g, split="dev", pair_idx=dp_idx, reserved_families=reserved_fams)
        dp_idx += 1
        for r in pair:
            ids = tok.encode(r.text, add_special_tokens=False).ids
            sp_gd.append(ids, eos_id, len(r.text.encode("utf-8")))
            gd_got += len(ids) + 1
    report["samples_accepted"]["grounded_qa"] = qa_samples
    report["sources"]["grounded_qa"] = {
        "target": qa_target, "raw_pool_tokens": qa_got, "unique_units": len(sp_g.lengths),
        "exact_dups_rejected": qa_dups, "pairs": p_idx,
    }

    # 3. V2 replay (independent RNG stream, without replacement)
    if use_replay and quotas["v2_replay"] > 0:
        rng_r = _source_rng(args.seed, "v2_replay")
        sp_r = get_spool(train_spools, "v2_replay", "tr")
        rep_q = {
            "fineweb-edu": int(round(quotas["v2_replay"] * 0.60)),
            "cosmopedia-v2": int(round(quotas["v2_replay"] * 0.20)),
            "tinystories": quotas["v2_replay"] - int(round(quotas["v2_replay"] * 0.60)) - int(round(quotas["v2_replay"] * 0.20)),
        }
        rep_rej = Counter()
        for rs, rq in rep_q.items():
            docs = list(v2_pool.get(rs, []))
            rng_r.shuffle(docs)
            got = 0
            for txt in docs:
                if got >= rq:
                    break
                if "\ufffd" in txt or any(m in txt for m in _CHAT_MARKERS):
                    rep_rej["bad_encoding_or_marker"] += 1
                    continue
                if len(re.findall(r"[\u4e00-\u9fff]", txt)) > 0.1 * len(txt):
                    rep_rej["non_english"] += 1
                    continue
                cl, _ = strip_boilerplate_paragraphs(txt, rs)
                if reserved_fams.intersection(extract_equations_from_text(cl)):
                    rep_rej["reserved_equation"] += 1
                    continue
                if len(cl) < 120:
                    rep_rej["short"] += 1
                    continue
                if rs == "cosmopedia-v2" and "course unit" in cl.lower() and rng_r.random() < 0.85:
                    rep_rej["course_unit_throttle"] += 1
                    continue
                ts = time.perf_counter()
                units = split_prose_units(cl, tok)
                t_tok += time.perf_counter() - ts
                for u in units:
                    if got + len(u) + 1 <= rq + 256:
                        u_txt = tok.decode(u, skip_special_tokens=False)
                        if fixed_dev_dir is not None and doc_hash(u_txt) in eval_hashes:
                            rep_rej["fixed_dev_overlap"] += 1
                            continue
                        if reserved_fams.intersection(extract_equations_from_text(u_txt)):
                            rep_rej["reserved_equation_unit"] += 1
                            continue
                        sp_r.append(u, eos_id, len(u_txt.encode("utf-8")))
                        got += len(u) + 1
        report["sources"]["v2_replay"] = {"target": quotas["v2_replay"], "tokens": sum(sp_r.lengths), "units": len(sp_r.lengths), "rejected": dict(rep_rej)}

    # 4. External HF streaming sources (independent per-source RNG streams)
    hf_order = ["squad", "fineweb-edu", "dclm", "simple_wiki", "cosmopedia-v2", "tinystories"]
    cache = getattr(args, "reuse_prose", None)
    if cache:
        old = verify_dataset_manifest(cache)
        if old["tokenizer_sha256"] != tok_sha:
            raise ValueError("Cached prose tokenizer mismatch")
        report["reused_manifest_sha256"] = file_sha256(cache / "manifest.json")
    for s in hf_order:
        sc = V3_SOURCES[s]
        tq = quotas[s]
        dq = dev_quotas.get(s, 0)
        rng_s = _source_rng(args.seed, s)
        sp_s = get_spool(train_spools, s, "tr")
        sp_sd = get_spool(dev_spools, s, "dv")
        print(f"Preparing {s} (train={tq:,}, dev={dq:,})...")
        if cache and s != "squad":
            # Reuse only checksummed, previously filtered prose, never broken protected spans.
            removed = 0
            for split, store in (("train", sp_s), ("v3_dev", sp_sd)):
                meta = old["splits"][split]
                part = meta["by_source"][s]
                with open(cache / f"{split}.bin", "rb") as f:
                    f.seek(2 * part["token_offset_start"])
                    for record in iter_records(f, part["tokens"], eos_id):
                        txt = tok.decode(record, skip_special_tokens=False)
                        if split == "train" and reserved_fams.intersection(extract_equations_from_text(txt)):
                            removed += 1
                            continue
                        store.append(record, eos_id, len(txt.encode("utf-8")))
            report["sources"][s] = {"target": tq, "reused": True, "reserved_removed": removed}
            continue
        tn0 = time.perf_counter()
        local = Path("data/v3_cache/squad/plain_text/train-00000-of-00001.parquet")
        if s == "squad" and local.exists():
            if file_sha256(local) != "ea7f52bac024f6b1bdc7aaa2a4ee302cba8c2fdc8d4a235cf18a9a5196b6175b":
                raise ValueError("SQuAD parquet checksum mismatch")
            import pyarrow.parquet as pq
            table = pq.read_table(local)
            indices = list(range(len(table)))
            rng_s.shuffle(indices)
            ds = (table.slice(i, 1).to_pylist()[0] for i in indices)
        else:
            ds = load_dataset(sc["repo"], sc["config"], split="train", streaming=True, revision=sc["revision"])
        if hasattr(ds, "shuffle"):
            buf = 5000 if s == "squad" else 1000
            ds = ds.shuffle(seed=rng_s.randint(1, 2**31 - 1), buffer_size=buf)
        t_net += time.perf_counter() - tn0

        rej = Counter()
        dom_counts = Counter()
        dom_cap = max(5, int(tq * 0.01 / 300))
        dev_passages = set(fixed_dev_passages) if s == "squad" else set()
        squad_pass_counts = Counter()
        squad_distinct_pass = set()
        dclm_bands = Counter()
        acc_samples: list[str] = []
        rej_samples: list[str] = []
        tok_got = 0
        dev_got = 0
        seen_rows = 0
        ouat_count = 0
        stories_count = 0
        course_unit_kept = 0
        bp_removed = 0
        near_dups = 0
        v2_ov = 0
        spare_extra = max(120000, int(tq * 0.80)) if s == "squad" else 0
        max_rows = int(max(4000, tq // 10))
        it_ds = iter(ds)

        while (tok_got < tq + spare_extra or dev_got < dq) and seen_rows < max_rows:
            tn1 = time.perf_counter()
            try:
                row = next(it_ds)
            except StopIteration:
                t_net += time.perf_counter() - tn1
                break
            t_net += time.perf_counter() - tn1
            seen_rows += 1

            if s == "squad":
                ctx = (row.get("context") or "").strip()
                q = (row.get("question") or "").strip()
                ans_list = (row.get("answers") or {}).get("text") or []
                starts = (row.get("answers") or {}).get("answer_start") or []
                if not (ctx and q and ans_list and starts):
                    rej["squad_incomplete"] += 1
                    continue
                ans = ans_list[0].strip()
                st0 = int(starts[0])
                if ctx[st0 : st0 + len(ans)] != ans:
                    rej["squad_offset_mismatch"] += 1
                    continue
                ctx_clean, _ = strip_boilerplate_paragraphs(ctx, s)
                if ans not in ctx_clean:
                    rej["squad_ans_lost_after_clean"] += 1
                    continue
                ph = doc_hash(ctx_clean)
                if ph in dev_passages or squad_pass_counts[ph] >= 2:
                    rej["squad_passage_cap"] += 1
                    continue
                raw_text = f"Passage: {ctx_clean}\nQuestion: {q}\nAnswer: {ans}"
            elif s == "simple_wiki":
                title = (row.get("title") or "").strip()
                body = (row.get("text") or "").strip()
                if title.lower().startswith("list of "):
                    rej["wiki_list_stub"] += 1
                    continue
                raw_text = f"{title}\n\n{body}" if title else body
            else:
                raw_text = (row.get("text") or "").strip()
                if s == "dclm":
                    fscore = row.get("fasttext_score")
                    if isinstance(fscore, (int, float)):
                        band = f"{int(fscore * 10) / 10:.1f}"
                        dclm_bands[band] += 1
                        if fscore < args.dclm_min_score:
                            rej["dclm_low_score"] += 1
                            continue

            if len(raw_text) < 100:
                rej["short"] += 1
                continue
            if "\ufffd" in raw_text:
                rej["replacement_char"] += 1
                continue
            if any(m in raw_text for m in _CHAT_MARKERS):
                rej["special_marker"] += 1
                continue

            dom = registrable_domain(row.get("url")) if s in ("fineweb-edu", "dclm") else None
            if dom and dom_counts[dom] >= dom_cap:
                rej["domain_cap"] += 1
                continue

            cleaned, b_rem = strip_boilerplate_paragraphs(raw_text, s)
            bp_removed += b_rem
            if len(cleaned) < 100:
                rej["short_after_clean"] += 1
                continue

            if reserved_fams.intersection(extract_equations_from_text(cleaned)):
                rej["reserved_equation"] += 1
                continue
            low = cleaned.lower()
            if s == "tinystories":
                is_ouat = "once upon a time" in low
                if is_ouat and stories_count >= 4 and (ouat_count + 1) / float(stories_count + 1) > 0.25:
                    rej["ouat_cap"] += 1
                    continue
            elif s == "cosmopedia-v2":
                if "course unit" in low:
                    if course_unit_kept >= max(1, int(len(sp_s.lengths) * 0.02)):
                        rej["course_unit_cap"] += 1
                        continue
                    course_unit_kept += 1
                lines = [ln for ln in cleaned.splitlines() if ln.strip()]
                if lines and sum(1 for ln in lines if _LIST_LINE_RE.match(ln)) / float(len(lines)) > 0.65:
                    rej["list_only"] += 1
                    continue

            h_raw = doc_hash(raw_text)
            h_clean = doc_hash(cleaned)
            if h_raw in frozen_val or h_clean in frozen_val:
                rej["frozen_val"] += 1
                continue
            if h_raw in frozen_test or h_clean in frozen_test:
                rej["frozen_test"] += 1
                continue
            if s == "squad":
                ph_check = doc_hash(f"Passage: {ctx_clean}")
                if ph_check in dev_passages or ph in dev_passages:
                    rej["squad_dev_overlap"] += 1
                    continue
            if h_raw in eval_hashes or h_clean in eval_hashes:
                rej["eval_prompt"] += 1
                continue
            existing_src = dedup.has_exact_source(h_clean)
            if existing_src is not None:
                if existing_src.startswith("v2:"):
                    rej["v2_exact_overlap"] += 1
                    v2_ov += 1
                    report["v2_overlap_drops"] += 1
                else:
                    rej["exact_dup"] += 1
                continue

            # For SQuAD, deduplicate by passage group instead of Q text (already capped at 2 Qs/passage)
            dedup_text = ctx_clean if s == "squad" else cleaned
            if s != "squad" or squad_pass_counts[ph] == 0:
                is_near, max_j = dedup.check_and_add_near(dedup_text, threshold=0.80)
                if is_near:
                    rej["near_dup"] += 1
                    near_dups += 1
                    if len(rej_samples) < 5:
                        rej_samples.append(f"[near_dup J={max_j:.2f}] {dedup_text[:120]}")
                    continue

            dedup.add_exact(h_clean, s)
            if dom:
                dom_counts[dom] += 1

            ts = time.perf_counter()
            if s == "squad":
                sq_ids = tok.encode(cleaned, add_special_tokens=False).ids
                doc_units = [] if len(sq_ids) + 1 > 512 else [sq_ids]
            else:
                doc_units = split_prose_units(cleaned, tok)
            t_tok += time.perf_counter() - ts
            if not doc_units:
                rej["empty_or_long_units"] += 1
                continue

            # Fill dev split deterministically using actual encoded-ID budgets (first fill dev cleanly per source)
            if dev_got < dq:
                u0 = doc_units[0]
                if dev_got + len(u0) + 1 <= dq + 512:
                    sp_sd.append(u0, eos_id, len(tok.decode(u0, skip_special_tokens=False).encode("utf-8")))
                    dev_got += len(u0) + 1
                    if s == "squad":
                        dev_passages.add(ph)
                    continue

            if tok_got >= tq + spare_extra:
                continue

            if s == "squad":
                squad_pass_counts[ph] += 1
                squad_distinct_pass.add(ph)

            for u in doc_units:
                if tok_got + len(u) + 1 > tq + spare_extra + 512:
                    continue
                u_txt = tok.decode(u, skip_special_tokens=False)
                if fixed_dev_dir is not None and doc_hash(u_txt) in eval_hashes:
                    rej["fixed_dev_unit_overlap"] += 1
                    continue
                if reserved_fams.intersection(extract_equations_from_text(u_txt)):
                    rej["reserved_equation_unit"] += 1
                    continue
                sp_s.append(u, eos_id, len(u_txt.encode("utf-8")))
                tok_got += len(u) + 1
            if s == "tinystories":
                stories_count += 1
                if "once upon a time" in low:
                    ouat_count += 1
            if len(acc_samples) < 5:
                acc_samples.append(cleaned[:220].replace("\n", " "))

        report["samples_accepted"][s] = acc_samples
        report["samples_rejected"][s] = rej_samples
        if s == "dclm":
            report["dclm_score_bands"] = dict(sorted(dclm_bands.items()))
        report["sources"][s] = {
            "target": tq, "raw_pool_tokens": tok_got, "dev_tokens": dev_got, "units": len(sp_s.lengths),
            "seen_rows": seen_rows, "boilerplate_paras_removed": bp_removed,
            "v2_exact_overlap_dropped": v2_ov, "near_dups_dropped": near_dups,
            "rejected": dict(rej),
            "ouat_share": round(ouat_count / max(stories_count, 1), 3) if s == "tinystories" else None,
            "distinct_passages": len(squad_distinct_pass) if s == "squad" else None,
        }
        print(f"  -> {s}: train={tok_got:,}/{tq:,} dev={dev_got:,}/{dq:,} seen={seen_rows:,} v2_ov={v2_ov} near={near_dups}")

    report["timings"]["minhash_s"] = round(dedup.t_minhash, 2)
    report["timings"]["sqlite_s"] = round(dedup.t_sqlite, 2)
    report["timings"]["tokenize_s"] = round(t_tok, 2)
    report["timings"]["network_s"] = round(t_net, 2)
    dedup.close()

    # 5. O(N) length-bucketed best-fit packing streamed directly to train.bin
    # Protected spans (math_logic, grounded_qa, squad) come FIRST, exact-aligned to 512 blocks!
    pack_order = ["math_logic", "grounded_qa", "squad", "v2_replay", "fineweb-edu", "dclm", "simple_wiki", "cosmopedia-v2", "tinystories"]
    tp0 = time.perf_counter()
    train_bin = staging / "train.bin"
    by_source_meta: dict[str, dict] = {}
    global_off = 0
    total_docs = 0
    total_bytes = 0
    with open(train_bin, "wb") as out_f:
        for src in pack_order:
            sp = train_spools.get(src)
            if sp is None or not sp.lengths:
                continue
            is_prot = bool(V3_SOURCES[src]["protected"])
            # Pair counterfactuals before selection to keep both variants.
            pairs = src == "grounded_qa"
            sizes = [a+b for a,b in zip(sp.lengths[::2], sp.lengths[1::2])] if pairs else sp.lengths
            ordered_idx, audit = bucket_best_fit_pack(
                sizes, block_size=512, initial_offset=global_off,
                align_exact_blocks=is_prot, seed=args.seed,
                target_blocks=round(quotas[src] / 512) if is_prot else None,
            )
            if pairs:
                ordered_idx = [i for pair in ordered_idx for i in (2*pair, 2*pair+1)]
            if is_prot:
                assert audit["content_cut"] == 0 and audit["eos_cut"] == 0, f"Protected cut in {src}: {audit}"
            report["packing_audit"][src] = audit
            start_off = global_off
            src_bytes = 0
            for idx in ordered_idx:
                arr = sp.read_unit(idx)
                out_f.write(arr.tobytes())
                global_off += len(arr)
                src_bytes += sp.byte_lens[idx]
            by_source_meta[src] = {
                "tokens": global_off - start_off,
                "utf8_bytes": src_bytes,
                "docs": len(ordered_idx),
                "token_offset_start": start_off,
                "token_offset_end": global_off,
            }
            total_docs += len(ordered_idx)
            total_bytes += src_bytes
            sp.close()
    t_pack = time.perf_counter() - tp0
    report["timings"]["pack_write_s"] = round(t_pack, 2)

    # 6. Write stratified v3_dev.bin inside manifest["splits"]["v3_dev"]
    dev_bin = staging / "v3_dev.bin"
    if fixed_dev_dir is not None and fixed_dev_manifest is not None:
        dev_bin.write_bytes((fixed_dev_dir / "v3_dev.bin").read_bytes())
        dev_meta = fixed_dev_manifest["splits"]["v3_dev"]
        dev_by_src = dev_meta["by_source"]
        dev_off = int(dev_meta["tokens"])
        dev_docs = int(dev_meta["docs"])
        dev_bytes = int(dev_meta["utf8_bytes"])
        for sp in dev_spools.values():
            sp.close()
    else:
        dev_by_src = {}
        dev_off = 0
        dev_docs = 0
        dev_bytes = 0
        with open(dev_bin, "wb") as df:
            for src, sp in dev_spools.items():
                if not sp.lengths:
                    sp.close()
                    continue
                s0 = dev_off
                sb = 0
                for idx in range(len(sp.lengths)):
                    arr = sp.read_unit(idx)
                    df.write(arr.tobytes())
                    dev_off += len(arr)
                    sb += sp.byte_lens[idx]
                dev_by_src[src] = {
                    "tokens": dev_off - s0,
                    "utf8_bytes": sb,
                    "docs": len(sp.lengths),
                    "token_offset_start": s0,
                    "token_offset_end": dev_off,
                }
                dev_docs += len(sp.lengths)
                dev_bytes += sb
                sp.close()

    # 7. Independent post-build binary equation scan (NO eval() of arbitrary text!)
    leaks_by_source: dict[str, int] = {}
    mm = np.memmap(train_bin, dtype="<u2", mode="r")
    try:
        for src, sm in by_source_meta.items():
            arr = mm[sm["token_offset_start"] : sm["token_offset_end"]]
            eos_pos = np.nonzero(arr == eos_id)[0]
            prev = 0
            hits = 0
            for ep in eos_pos:
                txt = tok.decode(arr[prev : int(ep)].tolist(), skip_special_tokens=False)
                prev = int(ep) + 1
                for fk in extract_equations_from_text(txt):
                    if fk in reserved_fams:
                        hits += 1
            leaks_by_source[src] = hits
    finally:
        if getattr(mm, "_mmap", None) is not None:
            mm._mmap.close()
    report["arith_v2_equation_hits_by_source"] = leaks_by_source
    for synth_src in ("math_logic", "grounded_qa"):
        assert leaks_by_source.get(synth_src, 0) == 0, f"Leak detected in {synth_src}: {leaks_by_source}"

    # Measure actual written direct vs worked math token share inside train.bin
    mm_check = np.memmap(train_bin, dtype="<u2", mode="r")
    try:
        m_sm = by_source_meta["math_logic"]
        m_arr = mm_check[m_sm["token_offset_start"] : m_sm["token_offset_end"]]
        m_eos = np.nonzero(m_arr == eos_id)[0]
        prev = 0
        w_direct = 0
        w_worked = 0
        for ep in m_eos:
            n_t = int(ep) + 1 - prev
            txt = tok.decode(m_arr[prev : int(ep)].tolist(), skip_special_tokens=False)
            prev = int(ep) + 1
            if txt.startswith("Worked example:"):
                w_worked += n_t
            else:
                w_direct += n_t
        report["sources"]["math_logic"]["written_direct_ids"] = w_direct
        report["sources"]["math_logic"]["written_worked_ids"] = w_worked
        report["sources"]["math_logic"]["written_direct_share"] = round(w_direct / max(w_direct + w_worked, 1), 4)
        report["sources"]["math_logic"]["written_worked_share"] = round(w_worked / max(w_direct + w_worked, 1), 4)
    finally:
        if getattr(mm_check, "_mmap", None) is not None:
            mm_check._mmap.close()

    # Keep frozen V2 val & test untouched for direct EXP-020 comparison
    v2_manifest = json.loads((V2_DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    for sp in ("val", "test"):
        (staging / f"{sp}.bin").write_bytes((V2_DATA_DIR / f"{sp}.bin").read_bytes())

    manifest = {
        "dataset_version": portable_relpath(out_dir),
        "sources_spec": V3_SOURCES,
        "token_quotas": quotas,
        "tokenizer": portable_relpath(TOKENIZER_PATH),
        "tokenizer_sha256": tok_sha,
        "vocab_size": 16384,
        "eos_id": eos_id,
        "special_token_ids": special_ids,
        "dtype": "<u2",
        "frozen_hashes": portable_relpath(FROZEN_HASHES_PATH),
        "frozen_hashes_sha256": file_sha256(FROZEN_HASHES_PATH),
        "arith_eval_v2": portable_relpath(ARITH_EVAL_V2_PATH),
        "arith_eval_v2_sha256": file_sha256(ARITH_EVAL_V2_PATH) if ARITH_EVAL_V2_PATH.is_file() else None,
        "parent_dataset": "data/english_v2/16k",
        "parent_model": "checkpoints/EXP-020_best.pt",
        "splits": {
            "train": {
                "tokens": int(global_off),
                "utf8_bytes": int(total_bytes),
                "docs": int(total_docs),
                "sha256": file_sha256(train_bin),
                "by_source": by_source_meta,
            },
            "v3_dev": {
                "tokens": int(dev_off),
                "utf8_bytes": int(dev_bytes),
                "docs": int(dev_docs),
                "sha256": file_sha256(dev_bin),
                "by_source": dev_by_src,
            },
            "val": v2_manifest["splits"]["val"],
            "test": v2_manifest["splits"]["test"],
        },
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report["timings"]["total_s"] = round(time.perf_counter() - t_total0, 2)
    report["total_stored_tokens"] = int(global_off)
    report["dev_stored_tokens"] = int(dev_off)
    report["train_bin_mb"] = round(train_bin.stat().st_size / (1024 ** 2), 2)
    for name, meta in by_source_meta.items():
        report["sources"][name]["written_ids"] = meta["tokens"]
        report["sources"][name]["written_units"] = meta["docs"]
    (staging / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    validate_pilot(staging, tok, quotas, total_budget, reserved_fams)
    # Keep the filtered pools (including unused spares) for local recovery.
    # Every record is terminated by EOS and can be read back with iter_records.
    (spool_dir / "checksums.json").write_text(json.dumps({
        f.name: file_sha256(f) for f in sorted(spool_dir.glob("*.bin"))
    }, indent=2), encoding="utf-8")
    for p in staging.glob("dedup.sqlite*"):
        p.unlink(missing_ok=True)

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging.replace(out_dir)
    print(f"\nPromoted {out_dir} | train={global_off:,} IDs | v3_dev={dev_off:,} IDs | total={report['timings']['total_s']}s")
    print(f"Leak scan (arith_v2 reserved families): {leaks_by_source}")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data/english_v3_pilot_fixed/16k")
    parser.add_argument("--total-tokens", type=int, default=5_000_000)
    parser.add_argument("--dev-tokens", type=int, default=200_000)
    parser.add_argument("--dclm-min-score", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-prose", type=Path, help="Verified pilot directory for offline prose reuse")
    parser.add_argument("--fixed-dev-dir", type=Path, help="Preserve v3_dev.bin byte-for-byte from this dir and exclude its docs from train")
    parser.add_argument("--math-direct-frac", type=float, default=0.70, help="Target token share of bare-integer direct math examples")
    parser.add_argument("--no-replay", action="store_true")
    args = parser.parse_args()
    build_english_v3_v2(args)


if __name__ == "__main__":
    main()
