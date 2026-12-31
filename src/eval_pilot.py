"""Comprehensive pilot evaluator for Grison V2 checkpoints (parent vs child)."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]

from artifacts import (  # noqa: E402
    build_model,
    config_from_dict,
    file_sha256,
    get_special_token_ids,
    load_trusted_training_checkpoint,
    resolve_tokenizer_path,
    verify_tokenizer_file,
    verify_dataset_manifest,
)
from eval_bpb import evaluate_bpb  # noqa: E402
from eval_tasks import evaluate_tasks  # noqa: E402
from sampling import generate_completion_with_stats  # noqa: E402


REP_PROMPTS = [
    ("once_lower", "once upon a time there was a little"),
    ("once_title", "Once upon a time, there was a little"),
    ("once_typo", "lon long ago, there was a small"),
    ("science_std", "Photosynthesis is the process by which"),
    ("science_typo", "photosythesis is the process where"),
    ("solar_std", "The solar system consists of"),
    ("wiki_std", "Water is a chemical compound made of"),
    ("story_dial", '"Look!" said Maya, pointing at the'),
]


def load_model_any(ckpt_path: Path, device: str):
    ckpt = load_trusted_training_checkpoint(ckpt_path, "cpu")
    raw_cfg = ckpt["config"]
    cfg = config_from_dict(raw_cfg, strict=False) if isinstance(raw_cfg, dict) else raw_cfg
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, ckpt


def extract_first_number(text: str) -> str | None:
    m = re.match(r"^\s*(-?\d+)", text)
    return m.group(1) if m else None


def strict_number(text: str, ended: bool) -> str | None:
    """A complete integer response. Never credit a truncated prefix."""
    value = text.strip()
    return value if ended and re.fullmatch(r"-?[0-9]+", value) else None


@torch.inference_mode()
def batched_greedy_generate(
    model: torch.nn.Module,
    tok,
    prompts: list[str],
    eos_id: int,
    device: str,
    max_new_tokens: int = 8,
    batch_size: int = 64,
    ban_token_ids: tuple[int, ...] = (),
    stops: list[bool] | None = None,
) -> list[str]:
    """Group equal-length prompts and restore output and stop flags in original order."""
    was_training = model.training
    model.eval()
    results: list[str] = []

    try:
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            enc = [tok.encode(p, add_special_tokens=False).ids or [eos_id] for p in chunk]
            bsz = len(enc)
            # We only need the unpadded prompt tokens if lengths match, OR pad carefully.
            # GrisonV2 uses RoPE (absolute positions 0..T-1), so left-padding shifts positions!
            # Group by exact length instead so positions match unbatched inference identically!
            by_len: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
            for j, ids in enumerate(enc):
                by_len[len(ids)].append((j, ids))
            chunk_out = [""] * bsz
            chunk_stops = [False] * bsz
            for plen, group in by_len.items():
                g_ids = torch.tensor([x[1] for x in group], dtype=torch.long, device=device)
                gen_ids = [[] for _ in range(len(group))]
                finished = [False] * len(group)
                cur = g_ids
                for _ in range(max_new_tokens):
                    idx_cond = cur[:, -model.config.block_size :]
                    logits, _ = model(idx_cond, last_token_only=True)
                    next_logits = logits[:, -1, :].float()
                    for bid in ban_token_ids:
                        if 0 <= bid < next_logits.size(-1):
                            next_logits[:, bid] = float("-inf")
                    nxt = torch.argmax(next_logits, dim=-1)
                    nxt_list = nxt.tolist()
                    all_done = True
                    for gi, tid in enumerate(nxt_list):
                        if not finished[gi]:
                            if tid == eos_id:
                                finished[gi] = True
                            else:
                                gen_ids[gi].append(tid)
                        if not finished[gi]:
                            all_done = False
                    cur = torch.cat((cur, nxt[:, None]), dim=1)
                    if all_done:
                        break
                for gi, (orig_j, _) in enumerate(group):
                    chunk_out[orig_j] = tok.decode(gen_ids[gi], skip_special_tokens=False)
                    chunk_stops[orig_j] = finished[gi]
            results.extend(chunk_out)
            if stops is not None:
                stops.extend(chunk_stops)
    finally:
        if was_training:
            model.train()
    return results


def eval_arith_v2(model, tok, arith_path: Path, eos_id: int, ban_ids: tuple[int, ...], device: str) -> dict:
    items = json.loads(arith_path.read_text(encoding="utf-8"))
    out = {}
    for mode, key in (("instruction", "prompt_instruction"), ("completion", "prompt_completion")):
        prompts = [it[key] for it in items]
        t0 = time.perf_counter()
        stops = []
        gens = batched_greedy_generate(
            model, tok, prompts, eos_id, device, max_new_tokens=8, batch_size=128, ban_token_ids=ban_ids, stops=stops
        )
        dt = time.perf_counter() - t0
        correct = 0
        invalid = 0
        prefix_correct = prefix_invalid = 0
        by_op = defaultdict(lambda: [0, 0])
        by_tier = defaultdict(lambda: [0, 0])
        samples = []
        for idx, (it, g) in enumerate(zip(items, gens)):
            prefix = extract_first_number(g)
            prefix_correct += int(prefix == str(it["answer"]))
            prefix_invalid += int(prefix is None)
            pred = strict_number(g, stops[idx])
            ok = (pred == str(it["answer"]))
            if pred is None:
                invalid += 1
            correct += int(ok)
            by_op[it["op"]][0] += int(ok)
            by_op[it["op"]][1] += 1
            by_tier[it["tier"]][0] += int(ok)
            by_tier[it["tier"]][1] += 1
            if idx < 10:
                samples.append({
                    "id": it["id"], "prompt": it[key], "gold": it["answer"],
                    "raw_gen": g, "ended": stops[idx], "pred": pred, "ok": ok,
                })
        n = len(items)
        out[mode] = {
            "scoring": "whole integer plus EOS within 8 generated tokens",
            "first_number": {"correct": prefix_correct, "invalid": prefix_invalid, "accuracy": prefix_correct / n},
            "truncated": stops.count(False),
            "outputs": {it["id"]: [g, ended] for it, g, ended in zip(items, gens, stops, strict=True)},
            "correct": correct,
            "total": n,
            "accuracy": correct / n,
            "invalid": invalid,
            "invalid_rate": invalid / n,
            "by_op": {k: {"correct": v[0], "total": v[1], "acc": v[0] / v[1]} for k, v in sorted(by_op.items())},
            "by_tier": {k: {"correct": v[0], "total": v[1], "acc": v[0] / v[1]} for k, v in sorted(by_tier.items())},
            "seconds": dt,
            "samples": samples,
        }
    return out


def norm_qa_answer(s: str) -> str:
    """Canonicalize harmless wrappers/punctuation for QA scoring without dropping negations."""
    t = " ".join(s.lower().strip().split()).rstrip(".,!?;:")
    for prefix in ("it is ", "the answer is ", "answer: ", "in the ", "on the ", "inside the ", "under the "):
        if t.startswith(prefix):
            t = t[len(prefix) :].strip()
    for suffix in (" ended up with it", " has it", " owns it", " at the end"):
        if t.endswith(suffix):
            t = t[: -len(suffix)].strip()
    return t


def normalized_qa_match(pred: str, gold: str) -> bool:
    """Strict exact match or exact canonicalized match (NO unrestricted suffix matching)."""
    p_clean = pred.strip().rstrip(".,!?;:")
    g_clean = gold.strip().rstrip(".,!?;:")
    if not g_clean:
        return False
    if p_clean.lower() == g_clean.lower():
        return True
    p_norm = norm_qa_answer(p_clean)
    g_norm = norm_qa_answer(g_clean)
    return bool(g_norm) and p_norm == g_norm


def eval_grounded_qa_pairs(model, tok, data_dir: Path, eos_id: int, ban_ids: tuple[int, ...], device: str) -> dict:
    manifest = verify_dataset_manifest(data_dir, splits=["val", "v3_dev"])
    sm = manifest["splits"]["v3_dev"]["by_source"]["grounded_qa"]
    mm = np.memmap(data_dir / "v3_dev.bin", dtype=np.uint16, mode="r")
    ids = mm[sm["token_offset_start"] : sm["token_offset_end"]].tolist()
    docs = []
    cur = []
    for x in ids:
        if x == eos_id:
            if cur:
                docs.append(tok.decode(cur, skip_special_tokens=False))
            cur = []
        else:
            cur.append(x)
    if cur:
        docs.append(tok.decode(cur, skip_special_tokens=False))

    prompts, golds = [], []
    valid_docs = 0
    for d in docs:
        marker = "Answer:"
        pos = d.rfind(marker)
        if pos == -1:
            continue
        p = d[: pos + len(marker)]
        g = d[pos + len(marker) :].strip().rstrip(".").strip()
        prompts.append(p)
        golds.append(g)
        valid_docs += 1

    t0 = time.perf_counter()
    gens = batched_greedy_generate(
        model, tok, prompts, eos_id, device, max_new_tokens=16, batch_size=64, ban_token_ids=ban_ids
    )
    dt = time.perf_counter() - t0

    item_ok = []
    item_norm_ok = []

    for g_raw, gold in zip(gens, golds):
        # Take up to first period or newline
        pred = g_raw.strip().split("\n")[0].split(".")[0].strip()
        ok = (pred.lower() == gold.lower())
        norm_ok = normalized_qa_match(pred, gold)
        item_ok.append((ok, pred, gold))
        item_norm_ok.append(norm_ok)

    n_items = len(item_ok)
    n_correct = sum(1 for x in item_ok if x[0])
    n_norm_correct = sum(1 for x in item_norm_ok if x)
    # Adjacent docs form counterfactual pairs (2k, 2k+1)
    n_pairs = n_items // 2
    pair_both = sum(1 for k in range(n_pairs) if item_ok[2 * k][0] and item_ok[2 * k + 1][0])
    pair_one = sum(1 for k in range(n_pairs) if item_ok[2 * k][0] != item_ok[2 * k + 1][0])
    pair_none = n_pairs - pair_both - pair_one
    pair_both_norm = sum(1 for k in range(n_pairs) if item_norm_ok[2 * k] and item_norm_ok[2 * k + 1])

    # Also score conditional probability margin on gold answer vs paired counterfactual gold answer
    @torch.inference_mode()
    def avg_lp(prompt: str, cont: str) -> float:
        p_ids = tok.encode(prompt, add_special_tokens=False).ids
        c_ids = tok.encode(" " + cont, add_special_tokens=False).ids
        if not c_ids:
            return float("-inf")
        full = (p_ids + c_ids)[-model.config.block_size :]
        x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([full[1:]], dtype=torch.long, device=device)
        logits, _ = model(x)
        lp = torch.nn.functional.log_softmax(logits.float(), dim=-1)
        tok_lp = lp[0, -len(c_ids) :, :].gather(1, y[0, -len(c_ids) :, None]).squeeze(1)
        return float(tok_lp.mean().item())

    pair_lp_ok = 0
    for k in range(n_pairs):
        p0, g0 = prompts[2 * k], golds[2 * k]
        p1, g1 = prompts[2 * k + 1], golds[2 * k + 1]
        if g0.lower() == g1.lower():
            continue
        ok0 = avg_lp(p0, g0) > avg_lp(p0, g1)
        ok1 = avg_lp(p1, g1) > avg_lp(p1, g0)
        if ok0 and ok1:
            pair_lp_ok += 1

    return {
        "valid_docs": valid_docs,
        "item_correct": n_correct,
        "item_acc": n_correct / max(n_items, 1),
        "item_norm_correct": n_norm_correct,
        "item_norm_acc": n_norm_correct / max(n_items, 1),
        "pairs": n_pairs,
        "pair_both_correct_greedy": pair_both,
        "pair_both_acc_greedy": pair_both / max(n_pairs, 1),
        "pair_both_correct_norm": pair_both_norm,
        "pair_both_acc_norm": pair_both_norm / max(n_pairs, 1),
        "pair_one_correct_greedy": pair_one,
        "pair_none_correct_greedy": pair_none,
        "pair_both_correct_lp": pair_lp_ok,
        "pair_both_acc_lp": pair_lp_ok / max(n_pairs, 1),
        "seconds": dt,
        "samples": [
            {"prompt": prompts[i], "gold": golds[i], "pred": item_ok[i][1], "ok": item_ok[i][0], "norm_ok": item_norm_ok[i]}
            for i in range(min(6, len(prompts)))
        ],
    }


def fourgram_rep_rate(text: str) -> float:
    words = text.lower().split()
    if len(words) < 4:
        return 0.0
    grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    return 1.0 - (len(set(grams)) / float(len(grams)))


def eval_repetition(model, tok, eos_id: int, ban_ids: tuple[int, ...], device: str) -> dict:
    max_new = 96
    greedy_reps, sampled_reps = [], []
    samples = []
    for name, prompt in REP_PROMPTS:
        p_len_chars = len(prompt)
        gt_full, _ = generate_completion_with_stats(
            model, tok, prompt, eos_id, device,
            max_new_tokens=max_new, greedy=True, ban_token_ids=ban_ids, seed=1234,
        )
        gt_gen = gt_full[p_len_chars:] if gt_full.startswith(prompt) else gt_full
        g_rep = fourgram_rep_rate(gt_gen)
        greedy_reps.append(g_rep)

        st_full, _ = generate_completion_with_stats(
            model, tok, prompt, eos_id, device,
            max_new_tokens=max_new, temperature=0.8, top_k=40, greedy=False,
            ban_token_ids=ban_ids, seed=1234,
        )
        st_gen = st_full[p_len_chars:] if st_full.startswith(prompt) else st_full
        s_rep = fourgram_rep_rate(st_gen)
        sampled_reps.append(s_rep)

        samples.append({
            "name": name,
            "prompt": prompt,
            "greedy_gen": gt_gen,
            "greedy_4gram_rep": g_rep,
            "sampled_gen": st_gen,
            "sampled_4gram_rep": s_rep,
        })
    return {
        "max_new_tokens": max_new,
        "seed": 1234,
        "greedy_mean_4gram_rep": sum(greedy_reps) / len(greedy_reps),
        "sampled_mean_4gram_rep": sum(sampled_reps) / len(sampled_reps),
        "samples": samples,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="data/english_v3_pilot_fixed/16k")
    ap.add_argument("--arith-eval", default="evals/grison_arith_v2_eval.json")
    ap.add_argument("--arith-v4-dev", default="", help="Optional unseen arith_v4_dev JSON to evaluate alongside arith_v2.")
    ap.add_argument("--v2-1-eval", default="evals/grison_eval_v2_1_dev.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = REPO_ROOT / args.ckpt
    data_dir = REPO_ROOT / args.data_dir
    arith_path = REPO_ROOT / args.arith_eval
    v21_path = REPO_ROOT / args.v2_1_eval

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    tok_path = resolve_tokenizer_path(manifest["tokenizer"])
    if not tok_path.is_file():
        tok_path = REPO_ROOT / manifest["tokenizer"]
    tok, tok_sha = verify_tokenizer_file(
        tok_path,
        expected_sha256=manifest["tokenizer_sha256"],
        expected_vocab_size=int(manifest["vocab_size"]),
    )
    special_ids = get_special_token_ids(tok)
    eos_id = special_ids["<|eos|>"]
    ban_ids = (special_ids["<|pad|>"], special_ids["<|user|>"], special_ids["<|assistant|>"])

    print(f"Loading {ckpt_path} on {device}...")
    model, ckpt = load_model_any(ckpt_path, device)
    if ckpt["meta"]["tokenizer_sha256"] != tok_sha:
        raise ValueError("Checkpoint and evaluation tokenizer mismatch")
    ckpt_sha = file_sha256(ckpt_path)

    def _native_bf16() -> bool:
        if device != "cuda":
            return False
        try:
            return bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            p = torch.cuda.get_device_properties(0)
            return bool(p.major >= 8 and torch.cuda.is_bf16_supported())

    eval_prec = "bf16" if _native_bf16() else "fp32"
    print(f"1/5 Evaluating frozen val.bin BPB (precision={eval_prec})...")
    val_res = evaluate_bpb(model, data_dir, split="val", batch_size=args.eval_batch_size, device=device, precision=eval_prec, check_tokenizer=False)
    print(f"  val BPB = {val_res['bpb']:.6f} | per_source = " + ", ".join(f"{k}={v['bpb']:.4f}" for k, v in val_res["per_source"].items()))

    print(f"2/5 Evaluating corrected v3_dev.bin BPB (precision={eval_prec})...")
    v3dev_res = evaluate_bpb(model, data_dir, split="v3_dev", batch_size=args.eval_batch_size, device=device, precision=eval_prec, check_tokenizer=False)
    print(f"  v3_dev BPB = {v3dev_res['bpb']:.6f} | per_source = " + ", ".join(f"{k}={v['bpb']:.4f}" for k, v in v3dev_res["per_source"].items()))

    print("3/5 Evaluating grison_arith_v2_eval.json (instruction & completion)...")
    arith_res = eval_arith_v2(model, tok, arith_path, eos_id, ban_ids, device)
    for m in ("instruction", "completion"):
        r = arith_res[m]
        print(f"  arith[{m}]: {r['correct']}/{r['total']} ({r['accuracy']:.2%}) | invalid={r['invalid']} ({r['invalid_rate']:.2%}) | {r['seconds']:.1f}s")

    arith_v4_res = None
    arith_v4_path = (REPO_ROOT / args.arith_v4_dev) if args.arith_v4_dev else None
    if arith_v4_path and arith_v4_path.is_file():
        print(f"3b/5 Evaluating unseen {args.arith_v4_dev}...")
        arith_v4_res = eval_arith_v2(model, tok, arith_v4_path, eos_id, ban_ids, device)
        for m in ("instruction", "completion"):
            r = arith_v4_res[m]
            print(f"  arith_v4[{m}]: {r['correct']}/{r['total']} ({r['accuracy']:.2%}) | invalid={r['invalid']} ({r['invalid_rate']:.2%})")

    print("4/5 Evaluating counterfactual grounded_qa pairs from v3_dev.bin...")
    qa_res = eval_grounded_qa_pairs(model, tok, data_dir, eos_id, ban_ids, device)
    print(
        f"  grounded_qa: item={qa_res['item_correct']}/{qa_res['valid_docs']} ({qa_res['item_acc']:.2%}) | "
        f"pair_greedy={qa_res['pair_both_correct_greedy']}/{qa_res['pairs']} ({qa_res['pair_both_acc_greedy']:.2%}) | "
        f"pair_lp={qa_res['pair_both_correct_lp']}/{qa_res['pairs']} ({qa_res['pair_both_acc_lp']:.2%})"
    )

    print("5/5 Evaluating Grison-Eval V2.1 & generated-only 4-gram repetition...")
    v21_items = json.loads(v21_path.read_text(encoding="utf-8"))
    v21_res = evaluate_tasks(model, tok, v21_items, device=device, eos_id=eos_id, compute_answer_only=True)
    # Strip per-item bulky details only? Keep summary + compact predictions for McNemar!
    v21_compact = {
        "primary_metric": v21_res["primary_metric"],
        "correct": v21_res["correct"],
        "total": v21_res["total"],
        "accuracy": v21_res["accuracy"],
        "wilson_95_ci": v21_res["wilson_95_ci"],
        "secondary": v21_res["secondary"],
        "baselines": v21_res["baselines"],
        "per_category": v21_res["per_category"],
        "item_ok": {d["id"]: bool(d["ok_primary"]) for d in v21_res["details"]},
    }
    print(f"  V2.1 primary={v21_res['correct']}/{v21_res['total']} ({v21_res['accuracy']:.2%}) CI={v21_res['wilson_95_ci']}")

    rep_res = eval_repetition(model, tok, eos_id, ban_ids, device)
    print(f"  4-gram rep (gen-only, max_new=96): greedy={rep_res['greedy_mean_4gram_rep']:.2%} | sampled={rep_res['sampled_mean_4gram_rep']:.2%}")

    payload = {
        "manifest_sha256": file_sha256(data_dir / "manifest.json"),
        "val_bin_sha256": file_sha256(data_dir / "val.bin"),
        "v3_dev_bin_sha256": file_sha256(data_dir / "v3_dev.bin"),
        "arith_sha256": file_sha256(arith_path),
        "v21_sha256": file_sha256(v21_path),
        "ckpt": args.ckpt,
        "ckpt_sha256": ckpt_sha,
        "ckpt_step": ckpt.get("step"),
        "data_dir": args.data_dir,
        "tokenizer_sha256": tok_sha,
        "val_bpb": val_res,
        "v3_dev_bpb": v3dev_res,
        "arith_v2": arith_res,
        "arith_v4_dev": arith_v4_res,
        "grounded_qa_cf": qa_res,
        "eval_v2_1": v21_compact,
        "repetition": rep_res,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
