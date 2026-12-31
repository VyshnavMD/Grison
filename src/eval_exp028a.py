"""Post-hoc EXP-028A evaluator for `_infer.pt` milestone and final `_last_infer.pt` checkpoints.

Primary decision metrics (NO public test sets like ARC/PIQA/HellaSwag touched!):
- EOS-prefixed document-reset `v3_dev` BPB (with `v3_dev_excl_math` explicitly separated!)
- EOS-prefixed document-reset `val` BPB
- Per-source BPB breakdown

Continuity & secondary metrics (enabled with `--full`, used on final `step=12,208` checkpoint):
- Original packed `val` & `v3_dev` BPB
- Grounded counterfactual QA (`grounded_qa_cf`)
- `evals/grison_arith_v4_dev.json` (240 items, strict exact+EOS)
- `evals/grison_r5_arith_unseen.json` (160 direct + 80 NL, strict exact+EOS)
- Greedy & sampled 4-gram repetition (8 prompts)
- 12 frozen factual/coherence/hallucination generation probes (`grison_r5_frozen_dev.json`)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from artifacts import (  # noqa: E402
    file_sha256,
    get_special_token_ids,
    load_inference_checkpoint,
    resolve_tokenizer_path,
    verify_tokenizer_file,
)
from eval_bpb import evaluate_bpb, evaluate_bpb_doc_reset  # noqa: E402
from eval_pilot import (  # noqa: E402
    batched_greedy_generate,
    eval_arith_v2,
    eval_grounded_qa_pairs,
    eval_repetition,
    strict_number,
)


def _compute_excl_math(res: dict) -> dict:
    ps = res["per_source"]
    nll = sum(v["text_nll"] for k, v in ps.items() if k != "math_logic")
    ub = sum(v["utf8_bytes"] for k, v in ps.items() if k != "math_logic")
    tgt = sum(v["text_targets"] for k, v in ps.items() if k != "math_logic")
    return {
        "bpb": nll / (math.log(2.0) * ub),
        "text_nll": nll,
        "text_targets": tgt,
        "utf8_bytes": ub,
    }


def _eval_unseen_arith_items(
    model, tok, items: list[dict], eos_id: int, ban_ids: tuple[int, ...], device: str
) -> dict:
    prompts = [it["prompt"] for it in items]
    stops: list[bool] = []
    outs = batched_greedy_generate(
        model, tok, prompts, eos_id, device,
        max_new_tokens=8, batch_size=64, ban_token_ids=ban_ids, stops=stops,
    )
    ok = {}
    correct = 0
    for it, out_txt, ended in zip(items, outs, stops):
        pred = strict_number(out_txt, ended)
        hit = (pred is not None and pred == str(it["answer"]).strip())
        ok[it["id"]] = hit
        if hit:
            correct += 1
    return {
        "correct": correct,
        "total": len(items),
        "accuracy": correct / max(len(items), 1),
        "item_ok": ok,
    }


def _eval_generation_probes(
    model, tok, probes: list[dict], eos_id: int, ban_ids: tuple[int, ...], device: str
) -> dict[str, str]:
    out: dict[str, str] = {}
    prompts = [p["prompt"] for p in probes]
    gens = batched_greedy_generate(
        model, tok, prompts, eos_id, device,
        max_new_tokens=64, batch_size=16, ban_token_ids=ban_ids,
    )
    for p, g in zip(probes, gens):
        out[p["id"]] = g
    return out


def evaluate_exp028a_checkpoint(
    ckpt_path: Path,
    data_dir: Path,
    *,
    device: str = "cuda",
    full: bool = False,
    batch_size: int = 8,
    packed_batch_size: int = 16,
) -> dict:
    t0 = time.perf_counter()
    ckpt_sha = file_sha256(ckpt_path)
    ckpt, cfg, model = load_inference_checkpoint(ckpt_path, device=device)
    model.float().eval()

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    tok_path = resolve_tokenizer_path(manifest["tokenizer"])
    tok, tok_sha = verify_tokenizer_file(
        tok_path,
        expected_sha256=manifest["tokenizer_sha256"],
        expected_vocab_size=cfg.vocab_size,
    )
    sids = get_special_token_ids(tok)
    eos_id = sids["<|eos|>"]
    ban_ids = (sids["<|pad|>"], sids["<|user|>"], sids["<|assistant|>"])

    val_dr = evaluate_bpb_doc_reset(model, data_dir, split="val", batch_size=batch_size, device=device, precision="fp32")
    dev_dr = evaluate_bpb_doc_reset(model, data_dir, split="v3_dev", batch_size=batch_size, device=device, precision="fp32")
    val_pk = evaluate_bpb(model, data_dir, split="val", batch_size=packed_batch_size, device=device, precision="fp32")
    dev_pk = evaluate_bpb(model, data_dir, split="v3_dev", batch_size=packed_batch_size, device=device, precision="fp32")

    out = {
        "ckpt": str(ckpt_path.name),
        "ckpt_sha256": ckpt_sha,
        "ckpt_step": ckpt.get("step"),
        "tokenizer_sha256": tok_sha,
        "data_dir": str(data_dir),
        "precision": "fp32",
        "val_doc_reset": val_dr,
        "v3_dev_doc_reset": dev_dr,
        "v3_dev_doc_reset_excl_math": _compute_excl_math(dev_dr),
        "val_packed": val_pk,
        "v3_dev_packed": dev_pk,
    }

    if full:
        out["grounded_qa_cf"] = eval_grounded_qa_pairs(model, tok, data_dir, eos_id, ban_ids, device)
        v4_path = REPO_ROOT / "evals" / "grison_arith_v4_dev.json"
        out["arith_v4_dev"] = eval_arith_v2(model, tok, v4_path, eos_id, ban_ids, device)
        unseen_path = REPO_ROOT / "evals" / "grison_r5_arith_unseen.json"
        unseen = json.loads(unseen_path.read_text(encoding="utf-8"))
        out["r5_arith_unseen"] = {
            "sha256": file_sha256(unseen_path),
            "direct": _eval_unseen_arith_items(model, tok, unseen["unseen_arith_direct"], eos_id, ban_ids, device),
            "nl": _eval_unseen_arith_items(model, tok, unseen["unseen_arith_nl"], eos_id, ban_ids, device),
        }
        out["repetition"] = eval_repetition(model, tok, eos_id, ban_ids, device)
        r5_dev_path = REPO_ROOT / "evals" / "grison_r5_frozen_dev.json"
        r5_dev = json.loads(r5_dev_path.read_text(encoding="utf-8"))
        out["generation_probes"] = _eval_generation_probes(
            model, tok, r5_dev["generation_probes"], eos_id, ban_ids, device
        )

    out["total_eval_seconds"] = round(time.perf_counter() - t0, 2)
    return out


def verify_milestone_checkpoint(
    ckpt_path: Path,
    expected_step: int,
    expected_tokenizer_sha256: str,
    *,
    expected_run_id: str | None = None,
    min_bytes: int = 0,
) -> dict:
    """Strictly verify an `*_infer.pt` milestone: metadata, step, finiteness, and forward logits."""
    p = Path(ckpt_path)
    if not p.is_file():
        raise RuntimeError(f"Missing milestone checkpoint: {p}")
    sz = p.stat().st_size
    if min_bytes and sz < min_bytes:
        raise RuntimeError(f"Short milestone checkpoint {p.name}: {sz} < {min_bytes} bytes")
    ck, cfg, model = load_inference_checkpoint(p, device="cpu")
    if ck.get("checkpoint_kind") != "inference":
        raise RuntimeError(f"{p.name}: unexpected checkpoint_kind={ck.get('checkpoint_kind')!r}")
    if int(ck.get("step", -1)) != int(expected_step):
        raise RuntimeError(f"{p.name}: step mismatch {ck.get('step')} != {expected_step}")
    meta = ck.get("meta") or {}
    if meta.get("tokenizer_sha256") != expected_tokenizer_sha256:
        raise RuntimeError(f"{p.name}: tokenizer_sha256 mismatch")
    if expected_run_id is not None and ck.get("run_id") not in (None, expected_run_id):
        raise RuntimeError(f"{p.name}: run_id mismatch {ck.get('run_id')!r} != {expected_run_id!r}")
    for name, tensor in ck["model"].items():
        if torch.is_floating_point(tensor) and not torch.isfinite(tensor).all():
            raise RuntimeError(f"{p.name}: non-finite checkpoint tensor {name}")
    for name, tensor in model.state_dict().items():
        if not torch.isfinite(tensor).all():
            raise RuntimeError(f"{p.name}: non-finite tensor {name}")
    probe_ids = torch.tensor([[min(2, cfg.vocab_size - 1), min(4, cfg.vocab_size - 1), min(6, cfg.vocab_size - 1), min(8, cfg.vocab_size - 1)]], dtype=torch.long)
    with torch.inference_mode():
        logits, _ = model(probe_ids)
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"{p.name}: non-finite forward logits")
    del model
    return {
        "path": p.name,
        "bytes": sz,
        "sha256": file_sha256(p),
        "step": int(ck["step"]),
        "run_id": ck.get("run_id"),
        "best_val_bpb": ck.get("best_val_bpb"),
    }


def select_exp028a_winner(
    results: dict,
    arms: list[dict],
    steps: int = 12208,
    *,
    control_id: str = "EXP-028A-LR2E5",
    min_excl_math_improvement: float = 0.003,
    max_val_regression: float = 0.002,
    max_gqa_pair_loss: int = 3,
    max_skip_frac: float = 0.002,
    close_margin: float = 0.003,
) -> dict:
    """Preregistered EXP-028A winner selection with manual-review gating.

    Flags `MANUAL_REVIEW` (never auto-declares a winner) when:
    - Control arm is unstable (`skip_frac >= max_skip_frac`, non-finite metrics, or step mismatch).
    - A passing challenger has excessive grounded QA loss (`> max_gqa_pair_loss` pairs).
    - Strong metric conflict exists between best `v3_dev_excl_math` and best `val_doc_reset`.
    """
    ctrl = results[control_id]
    c_ev = ctrl["evals"][str(steps)]
    c_cnt = ctrl["summary"]["counters"]
    c_skip_frac = c_cnt["skipped_updates"] / max(c_cnt["attempted_updates"], 1)
    c_excl = float(c_ev["v3_dev_doc_reset_excl_math"]["bpb"])
    c_val = float(c_ev["val_doc_reset"]["bpb"])
    c_gqa = int(c_ev["grounded_qa_cf"]["pair_both_correct_greedy"])

    manual_review_reasons: list[str] = []
    if (
        not math.isfinite(c_excl)
        or not math.isfinite(c_val)
        or c_skip_frac >= max_skip_frac
        or int(c_ev.get("ckpt_step", -1)) != steps
    ):
        manual_review_reasons.append(
            f"unstable_control(skip_frac={c_skip_frac:.5f},excl={c_excl},val={c_val},step={c_ev.get('ckpt_step')})"
        )

    comp = {
        "criteria": {
            "min_v3dev_excl_math_improvement": min_excl_math_improvement,
            "max_val_regression": max_val_regression,
            "max_grounded_pair_loss_before_investigate": max_gqa_pair_loss,
            "max_skip_frac": max_skip_frac,
            "close_margin_second_seed": close_margin,
        },
        "control_id": control_id,
        "arms": {},
        "recommendation": "RETAIN_ARM_A",
        "needs_second_seed": False,
        "needs_manual_review": False,
        "manual_review_reasons": manual_review_reasons,
    }

    passing: list[tuple[float, str, float, int]] = []
    best_val_arm = (c_val, control_id)
    for arm in arms:
        rid = arm["id"]
        ev = results[rid]["evals"][str(steps)]
        cnt = results[rid]["summary"]["counters"]
        skip_frac = cnt["skipped_updates"] / max(cnt["attempted_updates"], 1)
        excl = float(ev["v3_dev_doc_reset_excl_math"]["bpb"])
        val = float(ev["val_doc_reset"]["bpb"])
        gqa = int(ev["grounded_qa_cf"]["pair_both_correct_greedy"])
        metrics_finite = math.isfinite(excl) and math.isfinite(val) and math.isfinite(skip_frac)
        if metrics_finite and skip_frac < max_skip_frac and val < best_val_arm[0]:
            best_val_arm = (val, rid)
        d_excl = c_excl - excl if (metrics_finite and math.isfinite(c_excl)) else float("nan")
        d_val = val - c_val if (metrics_finite and math.isfinite(c_val)) else float("nan")
        gqa_loss = c_gqa - gqa
        flag_gqa = gqa_loss > max_gqa_pair_loss
        ok = (
            rid != control_id
            and metrics_finite
            and not any(r.startswith("unstable_control") for r in manual_review_reasons)
            and int(ev.get("ckpt_step", -1)) == steps
            and d_excl >= min_excl_math_improvement
            and d_val <= max_val_regression
            and skip_frac < max_skip_frac
        )
        if ok:
            passing.append((excl, rid, val, gqa_loss))
            if flag_gqa:
                manual_review_reasons.append(f"excessive_grounded_qa_loss:{rid}(lost={gqa_loss})")
        comp["arms"][rid] = {
            "lr": arm["lr"],
            "step": ev.get("ckpt_step"),
            "successful_updates": cnt["successful_updates"],
            "skipped_updates": cnt["skipped_updates"],
            "skip_frac": skip_frac,
            "tokens_consumed": cnt["tokens_consumed"],
            "val_doc_reset_bpb": val if math.isfinite(val) else None,
            "v3_dev_doc_reset_bpb": ev["v3_dev_doc_reset"]["bpb"] if math.isfinite(ev["v3_dev_doc_reset"]["bpb"]) else None,
            "v3_dev_excl_math_bpb": excl if math.isfinite(excl) else None,
            "val_packed_bpb": ev["val_packed"]["bpb"],
            "v3_dev_packed_bpb": ev["v3_dev_packed"]["bpb"],
            "best_val_packed_bpb_separate": results[rid]["summary"]["best_val_bpb"],
            "grounded_pairs_greedy": gqa,
            "arith_v4_inst": ev["arith_v4_dev"]["instruction"]["correct"],
            "r5_unseen_dir": ev["r5_arith_unseen"]["direct"]["correct"],
            "r5_unseen_nl": ev["r5_arith_unseen"]["nl"]["correct"],
            "sampled_rep4": ev["repetition"]["sampled_mean_4gram_rep"],
            "delta_excl_math_vs_A": d_excl if math.isfinite(d_excl) else None,
            "delta_val_vs_A": d_val if math.isfinite(d_val) else None,
            "gqa_pair_loss_vs_A": gqa_loss,
            "flag_investigate_gqa": flag_gqa,
            "passes_preregistered": ok,
        }

    if passing:
        passing.sort()
        top_excl, top_id, top_val, _ = passing[0]
        if len(passing) > 1 and abs(passing[1][0] - top_excl) < close_margin:
            comp["needs_second_seed"] = True
        if best_val_arm[1] != top_id and (top_val - best_val_arm[0]) >= close_margin:
            comp["needs_second_seed"] = True
            manual_review_reasons.append(
                f"conflicting_val_vs_v3dev:{top_id}(val={top_val:.5f})_vs_{best_val_arm[1]}(val={best_val_arm[0]:.5f})"
            )
        if manual_review_reasons:
            comp["needs_manual_review"] = True
            comp["recommendation"] = "MANUAL_REVIEW"
            comp["top_candidate"] = top_id
        else:
            comp["recommendation"] = top_id
    elif manual_review_reasons:
        comp["needs_manual_review"] = True
        comp["recommendation"] = "MANUAL_REVIEW"
    return comp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    res = evaluate_exp028a_checkpoint(
        Path(args.ckpt),
        Path(args.data_dir),
        device=args.device,
        full=args.full,
        batch_size=args.batch_size,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"[eval_exp028a] step={res['ckpt_step']} | "
        f"val_dr={res['val_doc_reset']['bpb']:.5f} | "
        f"v3_dev_dr={res['v3_dev_doc_reset']['bpb']:.5f} | "
        f"excl_math={res['v3_dev_doc_reset_excl_math']['bpb']:.5f} | "
        f"time={res['total_eval_seconds']}s"
    )


if __name__ == "__main__":
    main()
