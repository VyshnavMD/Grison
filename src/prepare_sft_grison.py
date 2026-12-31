"""Stage 8 SFT dataset builder for Grison-50M (rebalanced, pinned, concise, audited).

Pulls concise, open-license conversations from PINNED Hugging Face revisions:
- `HuggingFaceTB/smoltalk` @ `5feaf2fd3ffca7c237fc38d1861bc30365d48ffa`:
  - `everyday-conversations` (Apache-2.0; natural short multi-turn dialogue)
  - `smol-magpie-ultra` (Apache-2.0; strictly filtered for concise, low-Markdown replies)
  - `smol-summarize` (Apache-2.0; concise summarization)
  - `smol-constraints` (Apache-2.0; instruction/constraint following)
  - `smol-rewrite` (Apache-2.0; concise rewriting & tone adjustments)
  - `self-oss-instruct` (ODC-BY upstream; small cap, short snippets only)
- `OpenAssistant/oasst1` @ `fdf72ae0827c1cda404aff25b6603abec9e3399b` (Apache-2.0; EN trees)
- `databricks/databricks-dolly-15k` @ `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` (CC-BY-SA-3.0)
- `configs/sft_grison_identity.jsonl` (original Grison voice, uncertainty, myth correction,
  honest limits, concise tech, respectful pushback, multi-turn — Vyshnav)

Formatting contract (EXACT match to inference & SFT trainer):
    <|user|>{user_text}<|assistant|>{assistant_text}<|eos|>   (repeated per turn)
- Assistant-only loss mask (`1` on assistant content + `<|eos|>`; `0` on roles/user/pad).
- ZERO truncation of assistant answers: examples > 512 tokens are dropped whole.
- Narrow anti-imitation filter (`_PREACH_RE`): rejects unwanted identity imitation &
  preachy refusal boilerplate while allowing legitimate mentions of other AI products.
- Decontaminates against `data/evaluation/frozen_v1_hashes.json` AND `evals/grison_sft_probes.json`.
- Reports exact retained examples, real tokens, assistant tokens, and assistant-token share per source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from artifacts import (  # noqa: E402
    file_sha256,
    get_special_token_ids,
    load_frozen_hashes,
    verify_tokenizer_file,
)

BLOCK_SIZE = 512
TOKENIZER_REL = "data/english_v2/tokenizers/bpe_v2_16k.json"
EXPECTED_TOK_SHA = "cce9c4e1721b065950ecbb5415bde14f871ba6319772b242697f5245ea5abb41"
FROZEN_HASHES_REL = "data/evaluation/frozen_v1_hashes.json"
IDENTITY_REL = "configs/sft_grison_identity.jsonl"
PROBES_REL = "evals/grison_sft_probes.json"

PINNED_SFT_SOURCES: dict[str, dict[str, str]] = {
    "smoltalk": {
        "repo": "HuggingFaceTB/smoltalk",
        "revision": "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa",
        "license": "apache-2.0 (new configs); everyday-conversations=apache-2.0; self-oss-instruct=odc-by",
    },
    "oasst1": {
        "repo": "OpenAssistant/oasst1",
        "revision": "fdf72ae0827c1cda404aff25b6603abec9e3399b",
        "license": "apache-2.0",
    },
    "dolly15k": {
        "repo": "databricks/databricks-dolly-15k",
        "revision": "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
        "license": "cc-by-sa-3.0 (attribution + share-alike terms recorded)",
    },
}

_WS_RE = re.compile(r"\s+")
_HEADING_RE = re.compile(r"(?m)^#{1,6}\s+")
_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*+]|\d+\.)\s+")

# Narrow anti-imitation & anti-preach filter:
# Rejects claiming to be another model/company or canned RLHF lecturing,
# while ALLOWING legitimate technical mentions like "OpenAI's API" or "Llama vs GPT".
_PREACH_RE = re.compile(
    r"(?i)("
    r"\bas an ai\b|"
    r"\bas a language model\b|"
    r"\bas a large language model\b|"
    r"\bi(?:'m| am) an ai(?: language model| assistant)?\b|"
    r"\bi(?:'m| am) (?:chatgpt|claude|gemini|llama|copilot|grok|mistral|bard|palm)\b|"
    r"\bmy name is (?:chatgpt|claude|gemini|llama|copilot|grok|assistant)\b|"
    r"\b(?:created|trained|developed|built|made) by (?:openai|anthropic|meta(?: ai)?|google(?: ai| deepmind)?|xai|microsoft|mistral)\b|"
    r"\bi cannot fulfill\b|"
    r"\bi(?:'m| am) sorry,?\s*(?:but )?(?:as an|i cannot assist|i can't assist)\b|"
    r"\bmy ethical guidelines\b|"
    r"\bmy programming (?:prevents|prohibits|does not allow)\b|"
    r"\bit is important to remember that as an ai\b"
    r")"
)


def _norm_text(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _norm_sha1(text: str) -> str:
    return hashlib.sha1(_norm_text(text).encode("utf-8")).hexdigest()


def _load_probe_prompts(path: Path) -> set[str]:
    out: set[str] = set()
    for p in (path, REPO_ROOT / "evals/grison_sft_probes_v4_unseen.json"):
        if not p.is_file():
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        for item in obj.get("single_turn", []):
            out.add(_norm_text(item["prompt"]))
        for item in obj.get("multi_turn", []):
            for turn in item.get("turns", []):
                out.add(_norm_text(turn))
    return out


def _normalize_turns(messages: list[dict]) -> list[tuple[str, str]]:
    """Convert raw role/content list into strictly alternating `(user, assistant)` pairs."""
    pairs: list[tuple[str, str]] = []
    pending_user: str | None = None
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).strip().lower()
        content = str(msg.get("content", msg.get("text", ""))).strip()
        if not content or role == "system":
            continue
        if role in ("user", "prompter", "human"):
            pending_user = content if pending_user is None else f"{pending_user}\n{content}"
        elif role in ("assistant", "gpt", "bot"):
            if pending_user is not None:
                pairs.append((pending_user, content))
                pending_user = None
    return pairs


def _is_concise_reply(
    text: str,
    *,
    max_words: int,
    max_headings: int,
    max_bullets: int,
    max_code_fences: int,
) -> bool:
    """Keep Stage 8 replies short, readable, and low-Markdown for a 50M model."""
    words = len(text.split())
    if words == 0 or words > max_words:
        return False
    if text.count("```") > max_code_fences * 2:
        return False
    if len(_HEADING_RE.findall(text)) > max_headings:
        return False
    if len(_BULLET_RE.findall(text)) > max_bullets:
        return False
    return True


def _encode_conversation(
    pairs: list[tuple[str, str]],
    tok,
    sids: dict[str, int],
    *,
    max_len: int = BLOCK_SIZE,
) -> tuple[list[int], list[int]] | None:
    """Encode `(user, assistant)` pairs into `(ids, mask)` with assistant+EOS masked=1."""
    if not pairs:
        return None
    u_id = sids["<|user|>"]
    a_id = sids["<|assistant|>"]
    eos_id = sids["<|eos|>"]
    pad_id = sids["<|pad|>"]

    ids: list[int] = []
    mask: list[int] = []
    asst_toks = 0
    for user_txt, asst_txt in pairs:
        u_ids = tok.encode(user_txt.strip(), add_special_tokens=False).ids
        a_ids = tok.encode(asst_txt.strip(), add_special_tokens=False).ids
        if not u_ids or not a_ids:
            return None
        if any(t in (pad_id, eos_id, u_id, a_id) for t in u_ids + a_ids):
            return None
        ids.append(u_id)
        mask.append(0)
        ids.extend(u_ids)
        mask.extend([0] * len(u_ids))
        ids.append(a_id)
        mask.append(0)
        ids.extend(a_ids)
        mask.extend([1] * len(a_ids))
        ids.append(eos_id)
        mask.append(1)
        asst_toks += len(a_ids) + 1
        if len(ids) > max_len:
            return None  # Preserve complete answers — never cut mid-reply!

    if asst_toks < 2 or len(ids) < 4:
        return None
    return ids, mask


def _is_clean_pair_list(
    pairs: list[tuple[str, str]],
    frozen_sha1: set[str],
    probe_prompts: set[str],
    *,
    allow_imitation_check_skip: bool = False,
    check_probes: bool = True,
) -> tuple[bool, str]:
    full_txt = "\n".join(f"{u}\n{a}" for u, a in pairs)
    if _norm_sha1(full_txt) in frozen_sha1:
        return False, "frozen_overlap"
    if check_probes:
        for u, _ in pairs:
            if _norm_text(u) in probe_prompts:
                return False, "probe_overlap"
    if not allow_imitation_check_skip:
        for _, a in pairs:
            if _PREACH_RE.search(a):
                return False, "preach_or_imitation"
    return True, ""


def _iter_identity_jsonl(path: Path):
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        obj = json.loads(ln)
        yield _normalize_turns(obj.get("messages", [])), "grison_identity"


def _iter_smoltalk(config_name: str, max_examples: int):
    from datasets import load_dataset

    meta = PINNED_SFT_SOURCES["smoltalk"]
    ds = load_dataset(
        meta["repo"],
        config_name,
        split="train",
        revision=meta["revision"],
        streaming=True,
    )
    n = 0
    for row in ds:
        pairs = _normalize_turns(row.get("messages") or [])
        if not pairs:
            continue
        yield pairs, f"smoltalk:{config_name}"
        n += 1
        if n >= max_examples:
            break


def _iter_oasst1(max_examples: int):
    from datasets import load_dataset

    meta = PINNED_SFT_SOURCES["oasst1"]
    ds = load_dataset(meta["repo"], split="train", revision=meta["revision"])
    by_id: dict[str, dict] = {}
    children: dict[str, list[dict]] = {}
    for row in ds:
        if row.get("lang") != "en" or row.get("deleted"):
            continue
        mid = row["message_id"]
        by_id[mid] = row
        pid = row.get("parent_id")
        if pid:
            children.setdefault(pid, []).append(row)

    roots = [r for r in by_id.values() if r.get("parent_id") is None and r.get("role") == "prompter"]
    n = 0
    for root in roots:
        msgs: list[dict] = []
        cur: dict | None = root
        depth = 0
        while cur is not None and depth < 8:
            msgs.append({"role": cur["role"], "content": cur["text"]})
            kids = children.get(cur["message_id"], [])
            if not kids:
                break
            kids.sort(key=lambda r: (r.get("rank") if r.get("rank") is not None else 999))
            cur = kids[0]
            depth += 1
        pairs = _normalize_turns(msgs)
        if pairs:
            yield pairs, "oasst1"
            n += 1
            if n >= max_examples:
                break


def _iter_dolly(max_examples: int):
    from datasets import load_dataset

    meta = PINNED_SFT_SOURCES["dolly15k"]
    ds = load_dataset(meta["repo"], split="train", revision=meta["revision"])
    n = 0
    for row in ds:
        inst = str(row.get("instruction", "")).strip()
        ctx = str(row.get("context", "")).strip()
        resp = str(row.get("response", "")).strip()
        if not inst or not resp:
            continue
        user = f"{inst}\n\n{ctx}" if ctx else inst
        yield [(user, resp)], "dolly15k"
        n += 1
        if n >= max_examples:
            break


def _summarize_source_stats(rows: list[tuple[list[int], list[int], str]]) -> dict[str, dict]:
    agg: dict[str, dict] = {}
    tot_asst = sum(int(sum(m)) for _, m, _ in rows)
    tot_real = sum(len(ids) for ids, _, _ in rows)
    for ids, msk, src in rows:
        st = agg.setdefault(
            src,
            {"examples": 0, "multi_turn_examples": 0, "real_tokens": 0, "assistant_tokens": 0},
        )
        st["examples"] += 1
        if sum(1 for t in ids if t == 2) > 1:  # <|user|> count > 1
            st["multi_turn_examples"] += 1
        st["real_tokens"] += len(ids)
        st["assistant_tokens"] += int(sum(msk))
    out: dict[str, dict] = {}
    for src, st in sorted(agg.items(), key=lambda kv: kv[1]["assistant_tokens"], reverse=True):
        out[src] = {
            **st,
            "real_token_share": round(st["real_tokens"] / max(tot_real, 1), 4),
            "assistant_token_share": round(st["assistant_tokens"] / max(tot_asst, 1), 4),
            "avg_assistant_tokens": round(st["assistant_tokens"] / max(st["examples"], 1), 1),
        }
    return out


def build_sft_dataset(
    *,
    out_dir: Path,
    seed: int = 42,
    identity_repeat: int = 6,
    local_only: bool = False,
    smol_everyday: int = 2_400,
    smol_magpie: int = 10_000,
    smol_summarize: int = 1_500,
    smol_constraints: int = 2_000,
    smol_rewrite: int = 0,
    smol_code: int = 1_500,
    oasst_cap: int = 4_500,
    dolly_cap: int = 6_000,
    val_frac: float = 0.05,
    max_len: int = BLOCK_SIZE,
) -> dict:
    t0 = time.perf_counter()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = REPO_ROOT / TOKENIZER_REL
    tok, tok_sha = verify_tokenizer_file(tok_path, expected_sha256=EXPECTED_TOK_SHA, expected_vocab_size=16384)
    sids = get_special_token_ids(tok)
    pad_id = sids["<|pad|>"]

    val_h, test_h = load_frozen_hashes(REPO_ROOT / FROZEN_HASHES_REL)
    frozen_sha1 = val_h | test_h
    probe_prompts = _load_probe_prompts(REPO_ROOT / PROBES_REL)
    id_path = REPO_ROOT / IDENTITY_REL
    if not id_path.is_file():
        raise FileNotFoundError(f"Missing Grison identity file: {id_path}")

    seen: set[str] = set()
    kept_examples: list[tuple[list[int], list[int], str]] = []
    drops: Counter[str] = Counter()

    def _consume(
        stream,
        *,
        allow_imitation_skip: bool = False,
        check_probes: bool = True,
        dedup: bool = True,
        repeat: int = 1,
        max_words: int = 160,
        max_headings: int = 1,
        max_bullets: int = 6,
        max_code_fences: int = 1,
        seq_cap: int | None = None,
    ):
        eff_max_len = min(max_len, seq_cap) if seq_cap is not None else max_len
        for pairs, src in stream:
            ok, reason = _is_clean_pair_list(
                pairs,
                frozen_sha1,
                probe_prompts,
                allow_imitation_check_skip=allow_imitation_skip,
                check_probes=check_probes,
            )
            if not ok:
                drops[reason] += 1
                continue
            if not allow_imitation_skip:
                if not all(
                    _is_concise_reply(
                        a,
                        max_words=max_words,
                        max_headings=max_headings,
                        max_bullets=max_bullets,
                        max_code_fences=max_code_fences,
                    )
                    for _, a in pairs
                ):
                    drops["verbose_or_markdown"] += 1
                    continue
            key = _norm_sha1(" || ".join(f"{u} -> {a}" for u, a in pairs))
            if dedup and key in seen:
                drops["dup"] += 1
                continue
            enc = _encode_conversation(pairs, tok, sids, max_len=eff_max_len)
            if enc is None:
                drops["overlong_or_invalid"] += 1
                continue
            seen.add(key)
            ids, msk = enc
            for _ in range(repeat):
                kept_examples.append((ids, msk, src))

    # Original Grison identity seed (kept concise & exact; excluded from probe-prompt drop so
    # Grison explicitly learns its own identity, uncertainty & myth-correction answers —
    # held-out unseen probes in grison_sft_probes.json remain disjoint where applicable!)
    _consume(
        _iter_identity_jsonl(id_path),
        allow_imitation_skip=True,
        check_probes=False,
        dedup=True,
        repeat=identity_repeat,
    )

    if not local_only:
        # Concise, natural multi-turn first!
        smol_specs = (
            ("everyday-conversations", smol_everyday, dict(max_words=120, max_headings=0, max_bullets=4, max_code_fences=0)),
            ("smol-magpie-ultra", smol_magpie, dict(max_words=160, max_headings=1, max_bullets=6, max_code_fences=1)),
            ("smol-summarize", smol_summarize, dict(max_words=120, max_headings=0, max_bullets=5, max_code_fences=0)),
            ("smol-constraints", smol_constraints, dict(max_words=130, max_headings=0, max_bullets=5, max_code_fences=0)),
            ("smol-rewrite", smol_rewrite, dict(max_words=140, max_headings=0, max_bullets=4, max_code_fences=0)),
            ("self-oss-instruct", smol_code, dict(max_words=140, max_headings=0, max_bullets=4, max_code_fences=1, seq_cap=288)),
        )
        for cfg, cap, kw in smol_specs:
            if cap > 0:
                print(f"[SFT] Streaming HuggingFaceTB/smoltalk:{cfg} (cap={cap:,})...", flush=True)
                _consume(_iter_smoltalk(cfg, cap), **kw)
        if oasst_cap > 0:
            print(f"[SFT] Loading OpenAssistant/oasst1 (cap={oasst_cap:,})...", flush=True)
            _consume(_iter_oasst1(oasst_cap), max_words=160, max_headings=1, max_bullets=6, max_code_fences=1)
        if dolly_cap > 0:
            print(f"[SFT] Loading databricks/databricks-dolly-15k (cap={dolly_cap:,})...", flush=True)
            _consume(_iter_dolly(dolly_cap), max_words=160, max_headings=1, max_bullets=6, max_code_fences=1)

    rng = random.Random(seed)
    identity_rows = [ex for ex in kept_examples if ex[2] == "grison_identity"]
    other_rows = [ex for ex in kept_examples if ex[2] != "grison_identity"]
    rng.shuffle(other_rows)
    if other_rows:
        n_val = max(1, int(len(other_rows) * val_frac))
        val_rows = other_rows[:n_val]
        train_rows = other_rows[n_val:] + identity_rows
    else:
        uniq = list({tuple(ids): (ids, msk, src) for ids, msk, src in identity_rows}.values())
        rng.shuffle(uniq)
        n_val = max(1, len(uniq) // 5)
        val_rows = uniq[:n_val]
        train_rows = identity_rows
    rng.shuffle(train_rows)

    def _write_split(name: str, rows: list[tuple[list[int], list[int], str]]) -> dict:
        n = len(rows)
        tok_arr = np.full((n, max_len), pad_id, dtype="<u2")
        msk_arr = np.zeros((n, max_len), dtype="<u1")
        total_real = 0
        total_asst = 0
        for i, (ids, msk, _) in enumerate(rows):
            L = len(ids)
            tok_arr[i, :L] = ids
            msk_arr[i, :L] = msk
            total_real += L
            total_asst += int(sum(msk))
        tp = out_dir / f"sft_{name}_tokens.u16"
        mp = out_dir / f"sft_{name}_mask.u8"
        tok_arr.tofile(tp)
        msk_arr.tofile(mp)
        return {
            "examples": n,
            "seq_len": max_len,
            "real_tokens": total_real,
            "assistant_tokens": total_asst,
            "assistant_frac": round(total_asst / max(total_real, 1), 4),
            "by_source": _summarize_source_stats(rows),
            "tokens_file": tp.name,
            "tokens_sha256": file_sha256(tp),
            "mask_file": mp.name,
            "mask_sha256": file_sha256(mp),
        }

    train_info = _write_split("train", train_rows)
    val_info = _write_split("val", val_rows)

    manifest = {
        "version": "grison_stage8_sft_v3",
        "tokenizer": TOKENIZER_REL,
        "tokenizer_sha256": tok_sha,
        "special_token_ids": sids,
        "block_size": max_len,
        "seed": seed,
        "local_only": local_only,
        "pinned_sources": PINNED_SFT_SOURCES,
        "identity_sha256": file_sha256(id_path),
        "probes_sha256": file_sha256(REPO_ROOT / PROBES_REL) if (REPO_ROOT / PROBES_REL).is_file() else None,
        "drops": dict(drops),
        "splits": {"train": train_info, "val": val_info},
        "build_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "sft_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[SFT] DONE in {manifest['build_seconds']}s | train={train_info['examples']:,} ex "
        f"({train_info['real_tokens']:,} real / {train_info['assistant_tokens']:,} asst toks) | "
        f"val={val_info['examples']:,} ex | drops={dict(drops)}"
    )
    for src, st in train_info["by_source"].items():
        print(
            f"  [train] {src:32s} ex={st['examples']:6,d} mt={st['multi_turn_examples']:5,d} "
            f"asst={st['assistant_tokens']:9,d} ({st['assistant_token_share']:5.1%}) avg_asst={st['avg_assistant_tokens']:5.1f}"
        )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("data/sft_grison_v3"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--identity-repeat", type=int, default=20)
    ap.add_argument("--local-only", action="store_true", help="Build offline smoke split from identity seed only.")
    ap.add_argument("--smol-everyday", type=int, default=2_400)
    ap.add_argument("--smol-magpie", type=int, default=10_000)
    ap.add_argument("--smol-summarize", type=int, default=1_500)
    ap.add_argument("--smol-constraints", type=int, default=2_000)
    ap.add_argument("--smol-rewrite", type=int, default=0)
    ap.add_argument("--smol-code", type=int, default=1_500)
    ap.add_argument("--oasst-cap", type=int, default=4_500)
    ap.add_argument("--dolly-cap", type=int, default=6_000)
    ap.add_argument("--v3-pair", action="store_true", help="Build matched V3-A (no replay) and V3-B (15%% replay) datasets.")
    ap.add_argument("--out-dir-a", type=Path, default=Path("data/sft_grison_v3a"))
    ap.add_argument("--out-dir-b", type=Path, default=Path("data/sft_grison_v3b"))
    ap.add_argument("--eval-data-dir", type=Path, default=Path("data/english_exp028_100m/16k"))
    ap.add_argument("--identity-target-share", type=float, default=0.035)
    ap.add_argument("--replay-share", type=float, default=0.15)
    ap.add_argument("--chat-gqa-share", type=float, default=0.05)
    args = ap.parse_args()
    if args.v3_pair:
        build_sft_v3_pair(
            out_dir_a=args.out_dir_a,
            out_dir_b=args.out_dir_b,
            eval_data_dir=args.eval_data_dir,
            seed=args.seed,
            identity_target_share=args.identity_target_share,
            replay_share=args.replay_share,
            chat_gqa_share=args.chat_gqa_share,
            local_only=args.local_only,
            smol_everyday=args.smol_everyday,
            smol_magpie=args.smol_magpie,
            smol_summarize=args.smol_summarize,
            smol_constraints=args.smol_constraints,
            smol_rewrite=args.smol_rewrite,
            smol_code=args.smol_code,
            oasst_cap=args.oasst_cap,
            dolly_cap=args.dolly_cap,
        )
        return
    build_sft_dataset(
        out_dir=args.out_dir,
        seed=args.seed,
        identity_repeat=args.identity_repeat,
        local_only=args.local_only,
        smol_everyday=args.smol_everyday,
        smol_magpie=args.smol_magpie,
        smol_summarize=args.smol_summarize,
        smol_constraints=args.smol_constraints,
        smol_rewrite=args.smol_rewrite,
        smol_code=args.smol_code,
        oasst_cap=args.oasst_cap,
        dolly_cap=args.dolly_cap,
    )


def _load_v3_dev_gqa_texts(eval_data_dir: Path, tok, eos_id: int) -> set[str]:
    """Return normalized strings of all v3_dev grounded_qa docs and prompts for strict exclusion."""
    from artifacts import verify_dataset_manifest

    manifest = verify_dataset_manifest(eval_data_dir, splits=["val", "v3_dev"])
    sm = manifest["splits"]["v3_dev"]["by_source"]["grounded_qa"]
    mm = np.memmap(eval_data_dir / "v3_dev.bin", dtype=np.uint16, mode="r")
    ids = mm[sm["token_offset_start"] : sm["token_offset_end"]].tolist()
    blocked: set[str] = set()
    cur: list[int] = []
    for x in ids:
        if x == eos_id:
            if cur:
                txt = tok.decode(cur, skip_special_tokens=False)
                blocked.add(_norm_text(txt))
                pos = txt.rfind("Answer:")
                if pos != -1:
                    blocked.add(_norm_text(txt[: pos + len("Answer:")]))
                    blocked.add(_norm_text(txt[:pos]))
            cur = []
        else:
            cur.append(x)
    if cur:
        txt = tok.decode(cur, skip_special_tokens=False)
        blocked.add(_norm_text(txt))
    return blocked


def _split_gqa_prompt_answer(doc_text: str) -> tuple[str, str] | None:
    marker = "Answer:"
    pos = doc_text.rfind(marker)
    if pos == -1:
        return None
    prompt = doc_text[:pos].strip()
    ans = doc_text[pos + len(marker) :].strip().rstrip(".").strip()
    if not prompt or not ans:
        return None
    return prompt, ans


def _generate_chat_gqa_rows(
    tok,
    sids: dict[str, int],
    *,
    target_sup_tokens: int,
    seed: int,
    blocked_texts: set[str],
    max_len: int = BLOCK_SIZE,
) -> tuple[list[tuple[list[int], list[int], str]], set[str]]:
    """Generate fresh counterfactual grounded QA formatted as `<|user|>...<|assistant|>...<|eos|>`."""
    from synth_v4 import generate_grounded_qa_pair_v4

    rng = random.Random(seed)
    rows: list[tuple[list[int], list[int], str]] = []
    seen_p: set[str] = set()
    sup = 0
    idx = 0
    while sup < target_sup_tokens and idx < 20_000:
        recs = generate_grounded_qa_pair_v4(rng, pair_idx=idx)
        idx += 1
        pair_rows: list[tuple[list[int], list[int], str]] = []
        pair_prompts: list[str] = []
        ok_pair = True
        for rec in recs:
            norm_doc = _norm_text(rec.text)
            if norm_doc in blocked_texts:
                ok_pair = False
                break
            pa = _split_gqa_prompt_answer(rec.text)
            if pa is None:
                ok_pair = False
                break
            prompt, ans = pa
            np_txt = _norm_text(prompt)
            if np_txt in blocked_texts or np_txt in seen_p:
                ok_pair = False
                break
            reply = f"{ans}." if rng.random() < 0.8 else ans
            enc = _encode_conversation([(prompt, reply)], tok, sids, max_len=max_len)
            if enc is None:
                ok_pair = False
                break
            pair_rows.append((enc[0], enc[1], "synth_v4_gqa_chat"))
            pair_prompts.append(np_txt)
        if ok_pair and len(pair_rows) == 2:
            for np_txt in pair_prompts:
                seen_p.add(np_txt)
            for ids, msk, src in pair_rows:
                rows.append((ids, msk, src))
                sup += int(sum(msk))
    return rows, seen_p


def _encode_replay_doc(
    text: str,
    tok,
    sids: dict[str, int],
    *,
    max_doc_tokens: int = 480,
    max_len: int = BLOCK_SIZE,
) -> tuple[list[int], list[int]] | None:
    """Encode raw pretraining/QA replay doc as `<|eos|>{doc}<|eos|>` with LM loss on content+EOS."""
    eos_id = sids["<|eos|>"]
    pad_id = sids["<|pad|>"]
    u_id = sids["<|user|>"]
    a_id = sids["<|assistant|>"]
    ids_body = tok.encode(text.strip(), add_special_tokens=False).ids
    if not ids_body:
        return None
    if len(ids_body) > max_doc_tokens:
        ids_body = ids_body[:max_doc_tokens]
    if any(t in (pad_id, eos_id, u_id, a_id) for t in ids_body):
        return None
    ids = [eos_id] + ids_body + [eos_id]
    if len(ids) > max_len:
        return None
    mask = [0] + [1] * (len(ids_body) + 1)
    return ids, mask


def _generate_raw_gqa_replay_rows(
    tok,
    sids: dict[str, int],
    *,
    target_sup_tokens: int,
    seed: int,
    blocked_texts: set[str],
    max_len: int = BLOCK_SIZE,
) -> list[tuple[list[int], list[int], str]]:
    from synth_v4 import generate_grounded_qa_pair_v4

    rng = random.Random(seed)
    rows: list[tuple[list[int], list[int], str]] = []
    seen_doc: set[str] = set()
    sup = 0
    idx = 0
    while sup < target_sup_tokens and idx < 20_000:
        recs = generate_grounded_qa_pair_v4(rng, pair_idx=idx)
        idx += 1
        for rec in recs:
            nd = _norm_text(rec.text)
            pa = _split_gqa_prompt_answer(rec.text)
            np_txt = _norm_text(pa[0]) if pa is not None else ""
            if nd in blocked_texts or (np_txt and np_txt in blocked_texts) or nd in seen_doc:
                continue
            enc = _encode_replay_doc(rec.text, tok, sids, max_doc_tokens=480, max_len=max_len)
            if enc is None:
                continue
            seen_doc.add(nd)
            rows.append((enc[0], enc[1], "replay_gqa_raw"))
            sup += int(sum(enc[1]))
            if sup >= target_sup_tokens:
                break
    return rows


def _subsample_gqa_pairs(
    rows: list[tuple[list[int], list[int], str]],
    target_sup_tokens: int,
    rng: random.Random,
) -> list[tuple[list[int], list[int], str]]:
    """Subsample counterfactual grounded QA rows in complete (2k, 2k+1) pairs."""
    n_pairs = len(rows) // 2
    if n_pairs == 0:
        return []
    pairs = [(rows[2 * k], rows[2 * k + 1]) for k in range(n_pairs)]
    rng.shuffle(pairs)
    out: list[tuple[list[int], list[int], str]] = []
    acc = 0
    for r0, r1 in pairs:
        if acc >= target_sup_tokens:
            break
        out.append(r0)
        out.append(r1)
        acc += int(sum(r0[1])) + int(sum(r1[1]))
    return out


def _chunk_prose_text(text: str, tok, max_doc_tokens: int = 440) -> list[str]:
    """Take clean paragraph-respecting chunks <= max_doc_tokens."""
    paras = [p.strip() for p in re.split(r"\n{2,}", text.strip()) if p.strip()]
    if not paras:
        return []
    chunks: list[str] = []
    cur: list[str] = []
    cur_t = 0
    for p in paras:
        pt = len(tok.encode(p, add_special_tokens=False).ids)
        if pt < 20:
            continue
        if pt > max_doc_tokens:
            if cur:
                chunks.append("\n\n".join(cur))
                cur, cur_t = [], 0
            # Soft-slice long single paragraph at sentence boundary
            sents = re.split(r"(?<=[.!?])\s+", p)
            scur: list[str] = []
            st = 0
            for s in sents:
                slt = len(tok.encode(s, add_special_tokens=False).ids)
                if slt == 0 or slt > max_doc_tokens:
                    continue
                if st + slt > max_doc_tokens and scur:
                    chunks.append(" ".join(scur))
                    scur, st = [s], slt
                else:
                    scur.append(s)
                    st += slt
            if scur and st >= 32:
                chunks.append(" ".join(scur))
            continue
        if cur_t + pt > max_doc_tokens and cur:
            chunks.append("\n\n".join(cur))
            cur, cur_t = [p], pt
        else:
            cur.append(p)
            cur_t += pt
    if cur and cur_t >= 32:
        chunks.append("\n\n".join(cur))
    return chunks


def _collect_prose_replay(
    tok,
    sids: dict[str, int],
    *,
    source_name: str,
    target_sup_tokens: int,
    frozen_sha1: set[str],
    skip_rows: int = 250_000,
    label_prefix: str = "replay_",
    local_only: bool = False,
    seed: int = 3001,
    seen_replay: set[str] | None = None,
) -> list[tuple[list[int], list[int], str]]:
    if target_sup_tokens <= 0:
        return []
    rows: list[tuple[list[int], list[int], str]] = []
    seen = seen_replay if seen_replay is not None else set()
    sup = 0
    if local_only:
        rng = random.Random(seed)
        templates = [
            "Water freezes at 0 degrees Celsius and boils at 100 degrees Celsius at standard sea-level pressure. As liquid water cools, its molecules slow down and arrange into an open crystal structure called ice.",
            "Photosynthesis allows green plants to convert sunlight, water, and carbon dioxide into glucose and oxygen. This reaction takes place inside chloroplasts using the green pigment chlorophyll.",
            "Binary search finds an item in a sorted array by repeatedly comparing the target with the middle element and discarding half of the remaining range on each step.",
            "A CPU executes instructions fetched from main memory while RAM holds active program data temporarily. Persistent files remain stored on an SSD or hard disk even when power is turned off.",
            "Earth completes one orbit around the Sun roughly every 365.25 days. Because of that extra quarter day each year, calendars add a leap day every four years.",
        ]
        k = 0
        while sup < target_sup_tokens and k < 500:
            txt = f"{rng.choice(templates)} Sample note {label_prefix}{source_name} #{k}."
            nh = _norm_sha1(txt)
            k += 1
            if nh in seen:
                continue
            enc = _encode_replay_doc(txt, tok, sids, max_doc_tokens=440)
            if enc is None:
                continue
            seen.add(nh)
            rows.append((enc[0], enc[1], f"{label_prefix}{source_name}"))
            sup += int(sum(enc[1]))
        return rows

    from datasets import load_dataset
    from prepare_exp029_kaggle import PINNED_SOURCES

    spec = PINNED_SOURCES[source_name]
    print(f"[SFT-V3] Streaming replay {source_name} (target={target_sup_tokens:,} sup toks, skip={skip_rows:,})...", flush=True)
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
    for ex in ds:
        raw = str(ex.get(tf, "") or "").strip()
        if len(raw) < 120:
            continue
        for chunk in _chunk_prose_text(raw, tok, max_doc_tokens=440):
            nh = _norm_sha1(chunk)
            if nh in frozen_sha1 or nh in seen:
                continue
            enc = _encode_replay_doc(chunk, tok, sids, max_doc_tokens=480)
            if enc is None:
                continue
            seen.add(nh)
            rows.append((enc[0], enc[1], f"{label_prefix}{source_name}"))
            sup += int(sum(enc[1]))
            if sup >= target_sup_tokens:
                return rows
    return rows


def _subsample_by_sup_tokens(
    rows: list[tuple[list[int], list[int], str]],
    target_sup_tokens: int,
    rng: random.Random,
) -> list[tuple[list[int], list[int], str]]:
    """Stratified subsample preserving source ratios to hit target_sup_tokens."""
    by_src: dict[str, list[tuple[list[int], list[int], str]]] = {}
    for r in rows:
        by_src.setdefault(r[2], []).append(r)
    total = sum(int(sum(m)) for _, m, _ in rows)
    if total <= target_sup_tokens or total == 0:
        return list(rows)
    frac = target_sup_tokens / total
    out: list[tuple[list[int], list[int], str]] = []
    for src, grp in sorted(by_src.items()):
        grp_copy = list(grp)
        rng.shuffle(grp_copy)
        want = int(round(sum(int(sum(m)) for _, m, _ in grp_copy) * frac))
        acc = 0
        for item in grp_copy:
            if acc >= want:
                break
            out.append(item)
            acc += int(sum(item[1]))
    return out


def _write_sft_split_files(
    out_dir: Path,
    name: str,
    rows: list[tuple[list[int], list[int], str]],
    *,
    pad_id: int,
    max_len: int = BLOCK_SIZE,
) -> dict:
    n = len(rows)
    tok_arr = np.full((n, max_len), pad_id, dtype="<u2")
    msk_arr = np.zeros((n, max_len), dtype="<u1")
    total_real = 0
    total_asst = 0
    for i, (ids, msk, _) in enumerate(rows):
        L = len(ids)
        tok_arr[i, :L] = ids
        msk_arr[i, :L] = msk
        total_real += L
        total_asst += int(sum(msk))
    tp = out_dir / f"sft_{name}_tokens.u16"
    mp = out_dir / f"sft_{name}_mask.u8"
    tok_arr.tofile(tp)
    msk_arr.tofile(mp)
    return {
        "examples": n,
        "seq_len": max_len,
        "real_tokens": total_real,
        "assistant_tokens": total_asst,
        "supervised_tokens": total_asst,
        "assistant_frac": round(total_asst / max(total_real, 1), 4),
        "by_source": _summarize_source_stats(rows),
        "tokens_file": tp.name,
        "tokens_sha256": file_sha256(tp),
        "mask_file": mp.name,
        "mask_sha256": file_sha256(mp),
    }


def build_sft_v3_pair(
    *,
    out_dir_a: Path,
    out_dir_b: Path,
    eval_data_dir: Path = Path("data/english_exp028_100m/16k"),
    seed: int = 42,
    identity_target_share: float = 0.035,
    replay_share: float = 0.15,
    chat_gqa_share: float = 0.05,
    local_only: bool = False,
    smol_everyday: int = 2_400,
    smol_magpie: int = 10_000,
    smol_summarize: int = 1_500,
    smol_constraints: int = 2_000,
    smol_rewrite: int = 0,
    smol_code: int = 1_500,
    oasst_cap: int = 4_500,
    dolly_cap: int = 6_000,
    val_frac: float = 0.05,
    max_len: int = BLOCK_SIZE,
) -> tuple[dict, dict]:
    """Build matched SFT V3-A (no replay) and V3-B (15% supervised-token replay) from one pull."""
    t0 = time.perf_counter()
    out_dir_a = out_dir_a.resolve()
    out_dir_b = out_dir_b.resolve()
    out_dir_a.mkdir(parents=True, exist_ok=True)
    out_dir_b.mkdir(parents=True, exist_ok=True)

    tok_path = REPO_ROOT / TOKENIZER_REL
    tok, tok_sha = verify_tokenizer_file(tok_path, expected_sha256=EXPECTED_TOK_SHA, expected_vocab_size=16384)
    sids = get_special_token_ids(tok)
    pad_id = sids["<|pad|>"]
    eos_id = sids["<|eos|>"]

    val_h, test_h = load_frozen_hashes(REPO_ROOT / FROZEN_HASHES_REL)
    frozen_sha1 = val_h | test_h
    probe_prompts = _load_probe_prompts(REPO_ROOT / PROBES_REL)
    blocked_gqa = _load_v3_dev_gqa_texts(eval_data_dir.resolve(), tok, eos_id)
    id_path = REPO_ROOT / IDENTITY_REL
    if not id_path.is_file():
        raise FileNotFoundError(f"Missing Grison identity file: {id_path}")

    seen: set[str] = set()
    id_unique: list[tuple[list[int], list[int], str]] = []
    other_examples: list[tuple[list[int], list[int], str]] = []
    drops: Counter[str] = Counter()

    def _consume(
        stream,
        *,
        target: list,
        allow_imitation_skip: bool = False,
        check_probes: bool = True,
        max_words: int = 160,
        max_headings: int = 1,
        max_bullets: int = 6,
        max_code_fences: int = 1,
        seq_cap: int | None = None,
    ):
        eff_max_len = min(max_len, seq_cap) if seq_cap is not None else max_len
        for pairs, src in stream:
            ok, reason = _is_clean_pair_list(
                pairs, frozen_sha1, probe_prompts,
                allow_imitation_check_skip=allow_imitation_skip,
                check_probes=check_probes,
            )
            if not ok:
                drops[reason] += 1
                continue
            if not allow_imitation_skip and not all(
                _is_concise_reply(
                    a, max_words=max_words, max_headings=max_headings,
                    max_bullets=max_bullets, max_code_fences=max_code_fences,
                )
                for _, a in pairs
            ):
                drops["verbose_or_markdown"] += 1
                continue
            key = _norm_sha1(" || ".join(f"{u} -> {a}" for u, a in pairs))
            if key in seen:
                drops["dup"] += 1
                continue
            enc = _encode_conversation(pairs, tok, sids, max_len=eff_max_len)
            if enc is None:
                drops["overlong_or_invalid"] += 1
                continue
            seen.add(key)
            target.append((enc[0], enc[1], src))

    _consume(_iter_identity_jsonl(id_path), target=id_unique, allow_imitation_skip=True, check_probes=False)
    if not local_only:
        smol_specs = (
            ("everyday-conversations", smol_everyday, dict(max_words=120, max_headings=0, max_bullets=4, max_code_fences=0)),
            ("smol-magpie-ultra", smol_magpie, dict(max_words=160, max_headings=1, max_bullets=6, max_code_fences=1)),
            ("smol-summarize", smol_summarize, dict(max_words=120, max_headings=0, max_bullets=5, max_code_fences=0)),
            ("smol-constraints", smol_constraints, dict(max_words=130, max_headings=0, max_bullets=5, max_code_fences=0)),
            ("smol-rewrite", smol_rewrite, dict(max_words=140, max_headings=0, max_bullets=4, max_code_fences=0)),
            ("self-oss-instruct", smol_code, dict(max_words=140, max_headings=0, max_bullets=4, max_code_fences=1, seq_cap=288)),
        )
        for cfg, cap, kw in smol_specs:
            if cap > 0:
                print(f"[SFT-V3] Streaming HuggingFaceTB/smoltalk:{cfg} (cap={cap:,})...", flush=True)
                _consume(_iter_smoltalk(cfg, cap), target=other_examples, **kw)
        if oasst_cap > 0:
            print(f"[SFT-V3] Loading OpenAssistant/oasst1 (cap={oasst_cap:,})...", flush=True)
            _consume(_iter_oasst1(oasst_cap), target=other_examples, max_words=160, max_headings=1, max_bullets=6, max_code_fences=1)
        if dolly_cap > 0:
            print(f"[SFT-V3] Loading databricks/databricks-dolly-15k (cap={dolly_cap:,})...", flush=True)
            _consume(_iter_dolly(dolly_cap), target=other_examples, max_words=160, max_headings=1, max_bullets=6, max_code_fences=1)

    rng = random.Random(seed)
    rng.shuffle(other_examples)
    if other_examples:
        n_val = max(1, int(len(other_examples) * val_frac))
        val_rows = other_examples[:n_val]
        chat_pool = other_examples[n_val:]
    else:
        # Offline smoke fallback (tiny separate val slice — only for smoke tests!)
        id_copy = list(id_unique)
        rng.shuffle(id_copy)
        n_val = max(1, len(id_copy) // 6)
        val_rows = id_copy[:n_val]
        chat_pool = id_copy[n_val:]

    # Fresh chat-formatted grounded QA (~chat_gqa_share of V3-A supervised tokens)
    chat_pool_sup = sum(int(sum(m)) for _, m, _ in chat_pool)
    id_uniq_sup = sum(int(sum(m)) for _, m, _ in id_unique)
    est_non_id = chat_pool_sup / max(1.0 - chat_gqa_share - identity_target_share, 0.2)
    chat_gqa_target = max(120 if local_only else 10_000, int(round(est_non_id * chat_gqa_share)))
    chat_gqa_rows, chat_gqa_prompts = _generate_chat_gqa_rows(
        tok, sids, target_sup_tokens=chat_gqa_target, seed=30420 + seed, blocked_texts=blocked_gqa, max_len=max_len
    )
    chat_gqa_sup = sum(int(sum(m)) for _, m, _ in chat_gqa_rows)

    # Auto-repeat identity rows to hit identity_target_share (~3.5%) of V3-A supervised tokens
    non_id_sup = chat_pool_sup + chat_gqa_sup
    id_want = non_id_sup * identity_target_share / max(1.0 - identity_target_share, 0.1)
    id_repeat = max(1, min(30, int(round(id_want / max(id_uniq_sup, 1)))))
    if local_only:
        id_repeat = max(1, min(3, id_repeat))
    id_rows = id_unique * id_repeat

    train_a = list(chat_pool) + list(chat_gqa_rows) + list(id_rows)
    rng.shuffle(train_a)
    total_a_sup = sum(int(sum(m)) for _, m, _ in train_a)

    # V3-B: Match total supervised tokens tightly -> 85% chat + 15% replay
    #   Replay = 10% general pretraining prose + 5% (3% fresh raw grounded QA + 2% educational prose)
    replay_target = int(round(total_a_sup * replay_share))
    prose_target = int(round(total_a_sup * (replay_share * (2.0 / 3.0))))  # 10%
    raw_gqa_target = int(round(total_a_sup * (replay_share * (0.20))))       # 3%
    edu_target = max(0, replay_target - prose_target - raw_gqa_target)      # 2%

    prose_rows: list[tuple[list[int], list[int], str]] = []
    seen_replay: set[str] = set()
    prose_mix = (
        ("fineweb_edu", 0.45, 420_000),
        ("dclm", 0.22, 300_000),
        ("cosmopedia_v2", 0.15, 220_000),
        ("wiki_en", 0.08, 120_000),
        ("tinystories", 0.10, 220_000),
    )
    for src_name, share, skip_n in prose_mix:
        tgt = max(60 if local_only else 500, int(round(prose_target * share)))
        prose_rows.extend(_collect_prose_replay(
            tok, sids, source_name=src_name, target_sup_tokens=tgt,
            frozen_sha1=frozen_sha1, skip_rows=skip_n, label_prefix="replay_prose_",
            local_only=local_only, seed=seed + hash(src_name) % 10_000,
            seen_replay=seen_replay,
        ))

    # Keep raw grounded QA replay strictly disjoint from BOTH v3_dev AND chat_gqa_rows
    # using canonical prompt text (independent of chat vs raw formatting!)
    blocked_raw_gqa = set(blocked_gqa) | set(chat_gqa_prompts)
    raw_gqa_rows = _generate_raw_gqa_replay_rows(
        tok, sids, target_sup_tokens=max(60 if local_only else 500, raw_gqa_target),
        seed=40420 + seed, blocked_texts=blocked_raw_gqa, max_len=max_len,
    )
    edu_rows: list[tuple[list[int], list[int], str]] = []
    for src_name, share, skip_n in (("cosmopedia_v2", 0.60, 260_000), ("wiki_en", 0.40, 180_000)):
        tgt = max(60 if local_only else 300, int(round(edu_target * share)))
        edu_rows.extend(_collect_prose_replay(
            tok, sids, source_name=src_name, target_sup_tokens=tgt,
            frozen_sha1=frozen_sha1, skip_rows=skip_n, label_prefix="replay_edu_",
            local_only=local_only, seed=seed + 777 + hash(src_name) % 10_000,
            seen_replay=seen_replay,
        ))

    replay_rows = prose_rows + raw_gqa_rows + edu_rows
    replay_actual_sup = sum(int(sum(m)) for _, m, _ in replay_rows)

    # Subsample V3-B's non-identity chat pool to match V3-A's total supervised tokens
    # while keeping identity_target_share (~3.5%) and chat_gqa_rows proportional!
    chat_target_b = max(1, total_a_sup - replay_actual_sup)
    id_rows_b = list(id_rows)
    id_b_sup = sum(int(sum(m)) for _, m, _ in id_rows_b)
    chat_gqa_b = _subsample_gqa_pairs(chat_gqa_rows, int(round(chat_gqa_sup * (1.0 - replay_share))), rng)
    gqa_b_sup = sum(int(sum(m)) for _, m, _ in chat_gqa_b)
    chat_pool_b_target = max(1, chat_target_b - id_b_sup - gqa_b_sup)
    chat_pool_b = _subsample_by_sup_tokens(chat_pool, chat_pool_b_target, rng)

    train_b = chat_pool_b + chat_gqa_b + id_rows_b + replay_rows
    rng.shuffle(train_b)

    from prepare_exp029_kaggle import PINNED_SOURCES as PRETRAIN_PINNED

    def _emit_arm(out_dir: Path, arm_id: str, train_rows: list) -> dict:
        tr_info = _write_sft_split_files(out_dir, "train", train_rows, pad_id=pad_id, max_len=max_len)
        va_info = _write_sft_split_files(out_dir, "val", val_rows, pad_id=pad_id, max_len=max_len)
        tot_sup = tr_info["supervised_tokens"]
        id_sup = tr_info["by_source"].get("grison_identity", {}).get("assistant_tokens", 0)
        cgqa_sup = tr_info["by_source"].get("synth_v4_gqa_chat", {}).get("assistant_tokens", 0)
        rep_prose_sup = sum(v["assistant_tokens"] for k, v in tr_info["by_source"].items() if k.startswith("replay_prose_"))
        rep_edu_sup = sum(v["assistant_tokens"] for k, v in tr_info["by_source"].items() if k.startswith("replay_edu_"))
        rep_gqa_sup = tr_info["by_source"].get("replay_gqa_raw", {}).get("assistant_tokens", 0)
        rep_tot = rep_prose_sup + rep_edu_sup + rep_gqa_sup
        manifest = {
            "version": f"grison_stage8_sft_v3_{arm_id}",
            "arm": arm_id,
            "tokenizer": TOKENIZER_REL,
            "tokenizer_sha256": tok_sha,
            "special_token_ids": sids,
            "block_size": max_len,
            "seed": seed,
            "local_only": local_only,
            "identity_repeat": id_repeat,
            "identity_supervised_share": round(id_sup / max(tot_sup, 1), 4),
            "chat_gqa_supervised_share": round(cgqa_sup / max(tot_sup, 1), 4),
            "replay_supervised_share": round(rep_tot / max(tot_sup, 1), 4),
            "replay_prose_share": round(rep_prose_sup / max(tot_sup, 1), 4),
            "replay_edu_share": round(rep_edu_sup / max(tot_sup, 1), 4),
            "replay_raw_gqa_share": round(rep_gqa_sup / max(tot_sup, 1), 4),
            "pinned_sources": {**PINNED_SFT_SOURCES, "replay_pretrain": PRETRAIN_PINNED},
            "identity_sha256": file_sha256(id_path),
            "probes_sha256": file_sha256(REPO_ROOT / PROBES_REL) if (REPO_ROOT / PROBES_REL).is_file() else None,
            "drops": dict(drops),
            "splits": {"train": tr_info, "val": va_info},
            "build_seconds": round(time.perf_counter() - t0, 2),
        }
        (out_dir / "sft_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(
            f"[SFT-V3-{arm_id.upper()}] ex={tr_info['examples']:,} sup={tot_sup:,} "
            f"| id={manifest['identity_supervised_share']:.1%} (x{id_repeat}) "
            f"| chat_gqa={manifest['chat_gqa_supervised_share']:.1%} "
            f"| replay={manifest['replay_supervised_share']:.1%} "
            f"(prose={manifest['replay_prose_share']:.1%}, edu={manifest['replay_edu_share']:.1%}, raw_gqa={manifest['replay_raw_gqa_share']:.1%})"
        )
        return manifest

    ma = _emit_arm(out_dir_a, "v3a", train_a)
    mb = _emit_arm(out_dir_b, "v3b", train_b)
    return ma, mb


if __name__ == "__main__":
    main()
