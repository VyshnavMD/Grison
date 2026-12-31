"""Grison-Eval runner (supports V1 & V2 suites).

Predeclared PRIMARY scoring method: `mean_logprob` (length-normalized per choice token).
Also reports SECONDARY scoring methods:
- `total_logprob` (sum of conditional log-probs)
- `byte_norm_logprob` (sum of conditional log-probs per UTF-8 byte)
- `answer_only_baseline` (unconditional P(choice | EOS) mean log-prob)
- Exact choice-count `random_baseline` and `majority_position_baseline`
- 95% Wilson confidence interval, per-choice scores, prediction margins, and SHA-256 hashes.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from artifacts import (
    file_sha256,
    load_inference_checkpoint,
    resolve_tokenizer_path,
    verify_tokenizer_file,
)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


@torch.inference_mode()
def score_choice(
    model: torch.nn.Module,
    tok,
    prompt: str,
    choice: str,
    eos_id: int,
    device: str,
) -> tuple[float, float, float]:
    """Return (mean_logprob, total_logprob, byte_norm_logprob)."""
    p_ids = tok.encode(prompt, add_special_tokens=False).ids
    c_ids = tok.encode(choice, add_special_tokens=False).ids
    if not c_ids:
        return float("-inf"), float("-inf"), float("-inf")
    if not p_ids:
        p_ids = [eos_id]
    n_c = len(c_ids)
    max_ctx = model.config.block_size
    if n_c >= max_ctx:
        raise ValueError(f"Choice length ({n_c} toks) exceeds/equals context ({max_ctx}).")
    full = p_ids + c_ids
    if len(full) > max_ctx:
        full = full[-max_ctx:]

    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([full[1:]], dtype=torch.long, device=device)
    logits, _ = model(x)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    target_lp = log_probs[0, -n_c:, :].gather(1, y[0, -n_c:, None]).squeeze(1)

    total_lp = float(target_lp.sum().item())
    mean_lp = total_lp / float(n_c)
    n_bytes = max(len(choice.encode("utf-8")), 1)
    byte_lp = total_lp / float(n_bytes)
    return mean_lp, total_lp, byte_lp


def evaluate_tasks(
    model: torch.nn.Module,
    tok,
    items: list[dict],
    device: str,
    eos_id: int = 1,
    compute_answer_only: bool = True,
) -> dict:
    was_training = model.training
    model.eval()

    methods = ("mean_logprob", "total_logprob", "byte_norm_logprob")
    correct = {m: 0 for m in methods}
    ans_only_correct = 0
    cat_correct = defaultdict(int)
    cat_total = defaultdict(int)
    details = []
    pos_counts = Counter()
    rand_expected = 0.0

    try:
        for item in items:
            choices = item["choices"]
            ans = int(item["answer"])
            pos_counts[ans] += 1
            rand_expected += 1.0 / max(len(choices), 1)

            scored = [score_choice(model, tok, item["prompt"], c, eos_id, device) for c in choices]
            mean_s = [s[0] for s in scored]
            tot_s = [s[1] for s in scored]
            byte_s = [s[2] for s in scored]

            preds = {
                "mean_logprob": int(max(range(len(mean_s)), key=lambda i: mean_s[i])),
                "total_logprob": int(max(range(len(tot_s)), key=lambda i: tot_s[i])),
                "byte_norm_logprob": int(max(range(len(byte_s)), key=lambda i: byte_s[i])),
            }
            for m in methods:
                if preds[m] == ans:
                    correct[m] += 1

            cat = item["category"]
            cat_total[cat] += 1
            cat_correct[cat] += int(preds["mean_logprob"] == ans)

            # Margin between best correct and best wrong score under primary metric
            best_wrong = max((v for i, v in enumerate(mean_s) if i != ans), default=float("-inf"))
            margin = mean_s[ans] - best_wrong

            ao_pred = None
            if compute_answer_only:
                ao_s = [score_choice(model, tok, "", c, eos_id, device)[0] for c in choices]
                ao_pred = int(max(range(len(ao_s)), key=lambda i: ao_s[i]))
                ans_only_correct += int(ao_pred == ans)

            details.append({
                "id": item["id"],
                "category": cat,
                "answer": ans,
                "pred_mean": preds["mean_logprob"],
                "pred_total": preds["total_logprob"],
                "pred_byte": preds["byte_norm_logprob"],
                "pred_answer_only": ao_pred,
                "ok_primary": preds["mean_logprob"] == ans,
                "margin_mean": round(margin, 5),
                "scores_mean": [round(v, 5) for v in mean_s],
                "scores_total": [round(v, 5) for v in tot_s],
            })
    finally:
        model.train(was_training)

    n = len(items)
    per_category = {
        cat: {"correct": cat_correct[cat], "total": cat_total[cat], "accuracy": cat_correct[cat] / cat_total[cat]}
        for cat in sorted(cat_total)
    }
    ci_lo, ci_hi = wilson_ci(correct["mean_logprob"], n)
    maj_baseline = max(pos_counts.values()) / max(n, 1)

    return {
        "primary_metric": "mean_logprob",
        "total": n,
        "correct": correct["mean_logprob"],
        "accuracy": correct["mean_logprob"] / max(n, 1),
        "wilson_95_ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "secondary": {
            "total_logprob_correct": correct["total_logprob"],
            "total_logprob_accuracy": correct["total_logprob"] / max(n, 1),
            "byte_norm_correct": correct["byte_norm_logprob"],
            "byte_norm_accuracy": correct["byte_norm_logprob"] / max(n, 1),
        },
        "baselines": {
            "random_expected": rand_expected / max(n, 1),
            "majority_position": maj_baseline,
            "answer_only_mean": (ans_only_correct / max(n, 1)) if compute_answer_only else None,
        },
        "answer_position_counts": dict(sorted(pos_counts.items())),
        "per_category": per_category,
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/EXP-018_infer.pt"))
    parser.add_argument("--suite", type=Path, default=Path("evals/grison_eval_v2_dev.json"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt, cfg, model = load_inference_checkpoint(args.ckpt, device)
    meta = ckpt["meta"]
    tok_path = resolve_tokenizer_path(meta["tokenizer"])
    tok, tok_sha = verify_tokenizer_file(
        tok_path,
        expected_sha256=meta.get("tokenizer_sha256"),
        expected_vocab_size=cfg.vocab_size,
        expected_special_ids=meta.get("special_token_ids"),
    )
    eos_id = int(tok.token_to_id("<|eos|>"))
    items = json.loads(args.suite.read_text(encoding="utf-8"))
    res = evaluate_tasks(model, tok, items, device, eos_id=eos_id, compute_answer_only=True)
    res["provenance"] = {
        "suite": str(args.suite.as_posix()),
        "suite_sha256": file_sha256(args.suite),
        "checkpoint": str(args.ckpt.as_posix()),
        "checkpoint_sha256": file_sha256(args.ckpt),
        "tokenizer": str(tok_path.as_posix()),
        "tokenizer_sha256": tok_sha,
    }

    lo, hi = res["wilson_95_ci"]
    print(f"=== {args.suite.stem} ({args.ckpt.name}) ===")
    print(
        f"  PRIMARY (mean_logprob): {res['correct']}/{res['total']} ({res['accuracy']*100:.1f}%) "
        f"[95% CI: {lo*100:.1f}-{hi*100:.1f}%]"
    )
    print(
        f"  Secondary: total_lp={res['secondary']['total_logprob_accuracy']*100:.1f}% | "
        f"byte_norm={res['secondary']['byte_norm_accuracy']*100:.1f}%"
    )
    print(
        f"  Baselines: random={res['baselines']['random_expected']*100:.1f}% | "
        f"majority_pos={res['baselines']['majority_position']*100:.1f}% | "
        f"answer_only={res['baselines']['answer_only_mean']*100:.1f}%"
    )
    for cat, info in res["per_category"].items():
        print(f"    {cat:12s}: {info['correct']:2d}/{info['total']:2d} ({info['accuracy']*100:5.1f}%)")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
