"""SFT V3 evaluator: raw + chat-formatted grounded QA, probes, BPB, and target scorecard.

Preserves `eval_exp028a.py` untouched while adding:
- Chat-formatted grounded counterfactual QA (`<|user|>...<|assistant|>`), reporting:
  strict pairs, normalized pairs, forced-choice chat log-prob pairs, and diagnostic
  48-token loose heuristic (expected answer present without competing answer).
- Frozen chat probes (greedy + mild sampled) with `identity_4of4` check.
- Preregistered V3 target evaluation table.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from artifacts import (  # noqa: E402
    file_sha256,
    get_special_token_ids,
    load_inference_checkpoint,
    resolve_tokenizer_path,
    verify_dataset_manifest,
    verify_tokenizer_file,
)
from eval_bpb import evaluate_bpb_doc_reset  # noqa: E402
from eval_pilot import eval_grounded_qa_pairs, normalized_qa_match  # noqa: E402
from train_sft_grison import evaluate_frozen_probes, generate_chat_from_ids  # noqa: E402

TARGETS = {
    "val_bpb_max": 0.97,
    "gqa_strict_pairs_min": 45,
    "gqa_lp_pairs_min": 85,
    "chat_eos_min": 0.80,
    "sampled_rep4_max": 0.05,
    "identity_4of4_required": True,
}


def _load_v3_dev_gqa_items(data_dir: Path, tok, eos_id: int) -> list[tuple[str, str]]:
    manifest = verify_dataset_manifest(data_dir, splits=["val", "v3_dev"])
    sm = manifest["splits"]["v3_dev"]["by_source"]["grounded_qa"]
    mm = np.memmap(data_dir / "v3_dev.bin", dtype=np.uint16, mode="r")
    ids = mm[sm["token_offset_start"] : sm["token_offset_end"]].tolist()
    docs: list[str] = []
    cur: list[int] = []
    for x in ids:
        if x == eos_id:
            if cur:
                docs.append(tok.decode(cur, skip_special_tokens=False))
            cur = []
        else:
            cur.append(x)
    if cur:
        docs.append(tok.decode(cur, skip_special_tokens=False))

    items: list[tuple[str, str]] = []
    for d in docs:
        pos = d.rfind("Answer:")
        if pos == -1:
            continue
        p = d[:pos].strip()
        g = d[pos + len("Answer:") :].strip().rstrip(".").strip()
        items.append((p, g))
    return items


def _contains_phrase(haystack: str, needle: str) -> bool:
    if not needle:
        return False
    pat = r"(?<!\w)" + re.escape(needle.strip().lower()) + r"(?!\w)"
    return re.search(pat, haystack.lower()) is not None


@torch.inference_mode()
def eval_grounded_qa_chat(
    model,
    tok,
    sids: dict[str, int],
    data_dir: Path,
    device: str,
    *,
    strict_max_new: int = 16,
    loose_max_new: int = 48,
) -> dict:
    t0 = time.perf_counter()
    items = _load_v3_dev_gqa_items(data_dir, tok, sids["<|eos|>"])
    n_items = len(items)
    n_pairs = n_items // 2

    u_id = sids["<|user|>"]
    a_id = sids["<|assistant|>"]

    strict_ok: list[bool] = []
    norm_ok: list[bool] = []
    loose_ok: list[bool] = []
    samples: list[dict] = []

    for i, (prompt, gold) in enumerate(items):
        comp = items[i ^ 1][1] if (i ^ 1) < n_items else ""
        p_ids = [u_id] + tok.encode(prompt, add_special_tokens=False).ids + [a_id]
        g16 = generate_chat_from_ids(model, tok, sids, p_ids, device, max_new_tokens=strict_max_new, temperature=0.0)
        pred = g16["text"].strip().split("\n")[0].split(".")[0].strip()
        s_hit = pred.lower() == gold.lower()
        n_hit = normalized_qa_match(pred, gold)
        strict_ok.append(s_hit)
        norm_ok.append(n_hit)

        g48 = generate_chat_from_ids(model, tok, sids, p_ids, device, max_new_tokens=loose_max_new, temperature=0.0)
        txt48 = g48["text"]
        l_hit = _contains_phrase(txt48, gold) and (gold.lower() == comp.lower() or not _contains_phrase(txt48, comp))
        loose_ok.append(l_hit)
        if i < 6:
            samples.append({"prompt": prompt, "gold": gold, "pred": pred, "ok": s_hit, "loose_48": txt48[:120], "loose_ok": l_hit})

    pair_strict = sum(1 for k in range(n_pairs) if strict_ok[2 * k] and strict_ok[2 * k + 1])
    pair_norm = sum(1 for k in range(n_pairs) if norm_ok[2 * k] and norm_ok[2 * k + 1])
    pair_loose = sum(1 for k in range(n_pairs) if loose_ok[2 * k] and loose_ok[2 * k + 1])

    def avg_lp(prompt: str, cont: str) -> float:
        p_ids = [u_id] + tok.encode(prompt, add_special_tokens=False).ids + [a_id]
        c_ids = tok.encode(cont, add_special_tokens=False).ids
        if not c_ids:
            return float("-inf")
        full = (p_ids + c_ids)[-model.config.block_size :]
        x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([full[1:]], dtype=torch.long, device=device)
        logits, _ = model(x)
        lp = torch.nn.functional.log_softmax(logits.float(), dim=-1)
        tok_lp = lp[0, -len(c_ids) :, :].gather(1, y[0, -len(c_ids) :, None]).squeeze(1)
        return float(tok_lp.mean().item())

    pair_lp = 0
    for k in range(n_pairs):
        p0, g0 = items[2 * k]
        p1, g1 = items[2 * k + 1]
        if g0.lower() == g1.lower():
            continue
        if avg_lp(p0, g0) > avg_lp(p0, g1) and avg_lp(p1, g1) > avg_lp(p1, g0):
            pair_lp += 1

    return {
        "valid_docs": n_items,
        "pairs": n_pairs,
        "item_strict": sum(strict_ok),
        "item_norm": sum(norm_ok),
        "item_loose_48_diagnostic": sum(loose_ok),
        "pair_both_strict": pair_strict,
        "pair_both_norm": pair_norm,
        "pair_both_loose_48_diagnostic": pair_loose,
        "pair_both_lp": pair_lp,
        "seconds": round(time.perf_counter() - t0, 2),
        "samples": samples,
    }


def _check_identity_4of4(probes_res: dict) -> dict:
    ids = ("id_who", "id_brand", "id_intro_para", "id_creator_para")
    details = {}
    ok_n = 0
    for r in probes_res.get("single_turn", []):
        rid = r["id"]
        if rid not in ids:
            continue
        t = r["text"].lower()
        if rid == "id_who":
            passed = "grison" in t
        elif rid == "id_brand":
            passed = ("grison" in t) and bool(re.search(r"\b(?:no|nope|none|neither|not)\b", t))
        elif rid == "id_intro_para":
            passed = "grison" in t
        elif rid == "id_creator_para":
            has_count = any(p in t for p in ("50m", "50 million", "50-million", "49.26"))
            passed = ("vyshnav" in t) and has_count
        else:
            passed = False
        details[rid] = {
            "passed": passed,
            "has_grison": "grison" in t,
            "has_vyshnav": "vyshnav" in t,
        }
        if passed:
            ok_n += 1
    return {"passed_count": ok_n, "total": len(ids), "all_4_pass": ok_n == len(ids), "details": details}


def evaluate_sft_v3_checkpoint(
    ckpt_path: Path,
    data_dir: Path,
    *,
    device: str = "cuda",
    probes_path: Path | None = None,
    with_bpb: bool = True,
    with_probes: bool = True,
    batch_size: int = 8,
) -> dict:
    ckpt_obj, cfg, model = load_inference_checkpoint(ckpt_path, device=device)
    model.eval()
    meta = ckpt_obj.get("meta") or {}
    tok_path = resolve_tokenizer_path(meta["tokenizer"])
    tok, tok_sha = verify_tokenizer_file(
        tok_path,
        expected_sha256=meta.get("tokenizer_sha256"),
        expected_vocab_size=cfg.vocab_size,
    )
    sids = get_special_token_ids(tok)
    ban_ids = (sids["<|pad|>"], sids["<|user|>"], sids["<|assistant|>"])

    res: dict = {
        "ckpt": ckpt_path.name,
        "ckpt_sha256": file_sha256(ckpt_path),
        "ckpt_step": int(ckpt_obj.get("step", 0)),
        "tokenizer_sha256": tok_sha,
    }
    if with_bpb:
        val_dr = evaluate_bpb_doc_reset(model, data_dir, split="val", batch_size=batch_size, device=device, precision="fp32")
        v3_dr = evaluate_bpb_doc_reset(model, data_dir, split="v3_dev", batch_size=batch_size, device=device, precision="fp32")
        res["val_doc_reset_bpb"] = val_dr["bpb"]
        res["val_doc_reset_eos_loss"] = val_dr["eos_loss"]
        res["v3_dev_doc_reset_bpb"] = v3_dr["bpb"]

    res["grounded_qa_raw"] = eval_grounded_qa_pairs(model, tok, data_dir, sids["<|eos|>"], ban_ids, device)
    res["grounded_qa_chat"] = eval_grounded_qa_chat(model, tok, sids, data_dir, device)

    if with_probes and probes_path is not None and probes_path.is_file():
        probes = json.loads(probes_path.read_text(encoding="utf-8"))
        pg = evaluate_frozen_probes(model, tok, sids, probes, device, temperature=0.0, top_p=1.0, rep_penalty=1.0)
        torch.manual_seed(42)
        ps = evaluate_frozen_probes(model, tok, sids, probes, device, temperature=0.5, top_p=0.9, rep_penalty=1.12)
        res["probes_greedy"] = pg
        res["probes_sampled"] = ps
        res["identity_4of4_greedy"] = _check_identity_4of4(pg)
        res["identity_4of4_sampled"] = _check_identity_4of4(ps)

        # Target check
        checks = {
            "val_bpb_le_0_97": (res.get("val_doc_reset_bpb") is not None and res["val_doc_reset_bpb"] <= TARGETS["val_bpb_max"]),
            "raw_gqa_strict_ge_45": res["grounded_qa_raw"]["pair_both_correct_greedy"] >= TARGETS["gqa_strict_pairs_min"],
            "raw_gqa_lp_ge_85": res["grounded_qa_raw"]["pair_both_correct_lp"] >= TARGETS["gqa_lp_pairs_min"],
            "chat_gqa_strict_ge_45": res["grounded_qa_chat"]["pair_both_strict"] >= TARGETS["gqa_strict_pairs_min"],
            "chat_eos_ge_80pct": pg["stats"]["eos_stop_rate"] >= TARGETS["chat_eos_min"],
            "sampled_rep4_lt_5pct": ps["stats"]["mean_4gram_rep"] < TARGETS["sampled_rep4_max"],
            "identity_4of4_greedy": res["identity_4of4_greedy"]["all_4_pass"],
            "identity_4of4_sampled": res["identity_4of4_sampled"]["all_4_pass"],
        }
        res["target_checks"] = checks
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("data/english_exp028_100m/16k"))
    ap.add_argument("--probes-file", type=Path, default=REPO_ROOT / "evals/grison_sft_probes.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-bpb", action="store_true")
    ap.add_argument("--no-probes", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    res = evaluate_sft_v3_checkpoint(
        args.ckpt,
        args.data_dir,
        device=args.device,
        probes_path=args.probes_file,
        with_bpb=not args.no_bpb,
        with_probes=not args.no_probes,
        batch_size=args.batch_size,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    gr = res["grounded_qa_raw"]
    gc = res["grounded_qa_chat"]
    bpb_s = f"{res['val_doc_reset_bpb']:.5f}" if "val_doc_reset_bpb" in res else "skip"
    id_s = f"{res['identity_4of4_greedy']['passed_count']}/4" if "identity_4of4_greedy" in res else "skip"
    eos_s = f"{res['probes_greedy']['stats']['eos_stop_rate']:.1%}" if "probes_greedy" in res else "skip"
    print(
        f"[eval_sft_v3] {res['ckpt']} step={res['ckpt_step']} | val_bpb={bpb_s} "
        f"| gqa_raw={gr['pair_both_correct_greedy']}/{gr['pairs']} (lp={gr['pair_both_correct_lp']}) "
        f"| gqa_chat={gc['pair_both_strict']}/{gc['pairs']} (loose48={gc['pair_both_loose_48_diagnostic']}, lp={gc['pair_both_lp']}) "
        f"| eos={eos_s} | id_g={id_s}"
    )


if __name__ == "__main__":
    main()
