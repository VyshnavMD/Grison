"""Correctness & compatibility test suite for Grison V2 (RMSNorm, RoPE, SwiGLU, GQA)."""

import json
import math
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from artifacts import (
    SAMPLER_VERSION,
    SCHEDULE_VERSION,
    build_model,
    export_inference_checkpoint,
    load_inference_checkpoint,
    load_model_config,
    verify_resume_compat,
    verify_tokenizer_file,
)
from eval_bpb import evaluate_bpb
from model_v2 import (
    GrisonV2,
    GrisonV2Config,
    RMSNorm,
    SwiGLU,
    V2CausalSelfAttention,
    analytical_v2_params,
    apply_rotary_emb,
    precompute_rope_cache,
)
from train_grison_mini import (
    make_optimizer,
    maybe_compile_loss_fn,
    run_optimizer_update,
    save_checkpoint,
)


def _copy_expand_to_native(m_src: GrisonV2, m_dst: GrisonV2) -> None:
    m_dst.load_state_dict(m_src.state_dict(), strict=True)


def _copy_fused_to_separate_swiglu(src: SwiGLU, dst: SwiGLU) -> None:
    with torch.no_grad():
        g, u = src.w_gate_up.weight.chunk(2, dim=0)
        dst.w_gate.weight.copy_(g)
        dst.w_up.weight.copy_(u)
        dst.w_down.weight.copy_(src.w_down.weight)


def _base_v2_meta(cfg: GrisonV2Config, name: str = "v2_test") -> dict:
    return {
        "model_config_name": name,
        "architecture": cfg.architecture,
        "n_kv_head": cfg.n_kv_head,
        "intermediate_size": cfg.intermediate_size,
        "rmsnorm_eps": cfg.rmsnorm_eps,
        "rope_theta": cfg.rope_theta,
        "swiglu_fused": cfg.swiglu_fused,
        "gqa_mode": cfg.gqa_mode,
        "dataset_version": "synthetic",
        "manifest_sha256": "a" * 64,
        "train_bin_sha256": "b" * 64,
        "val_bin_sha256": "c" * 64,
        "tokenizer": "tok.json",
        "tokenizer_sha256": "d" * 64,
        "vocab_size": cfg.vocab_size,
        "special_token_ids": {"<|eos|>": 1},
        "block_size": cfg.block_size,
        "effective_tokens": 32,
        "microbatch": 2,
        "grad_accum_steps": 1,
        "precision": "fp32",
        "use_sdpa": cfg.use_sdpa,
        "optimizer_type": "AdamW",
        "betas": [0.9, 0.95],
        "weight_decay": 0.1,
        "grad_clip": 1.0,
        "peak_lr": 1e-3,
        "min_lr": 1e-4,
        "warmup_steps": 2,
        "total_updates": 10,
        "schedule_version": SCHEDULE_VERSION,
        "num_blocks": 20,
        "sampler_version": SAMPLER_VERSION,
        "seed": 42,
    }


class GrisonV2Tests(unittest.TestCase):
    def test_v2_config_param_counts_and_dimensions(self):
        expected = {
            "grison_50m_v2_mha_16k.json": (49_262_400, 9, 1536, 1728),
            "grison_50m_v2_gqa_eff_16k.json": (44_838_720, 3, 1536, 960),
            "grison_50m_v2_gqa_ffn_16k.json": (49_262_400, 3, 1792, 960),
        }
        for fname, (exp_params, exp_kv, exp_ffn, exp_qkv_out) in expected.items():
            _, cfg, actual = load_model_config(ROOT / "configs" / fname)
            self.assertEqual(actual, exp_params, fname)
            self.assertEqual(analytical_v2_params(cfg), exp_params, fname)
            self.assertEqual(cfg.n_kv_head, exp_kv, fname)
            self.assertEqual(cfg.intermediate_size, exp_ffn, fname)
            self.assertEqual(cfg.dropout, 0.0, fname)
            m = build_model(cfg)
            self.assertEqual(m.blocks[0].attn.qkv_proj.out_features, exp_qkv_out, fname)
            self.assertEqual(m.blocks[0].attn.qkv_proj.in_features, 576, fname)
            self.assertIsNone(m.blocks[0].attn.qkv_proj.bias)

    def test_v2_invalid_gqa_and_rope_configs_rejected(self):
        with self.assertRaises(ValueError):
            GrisonV2Config(n_head=9, n_kv_head=4, n_embd=576)  # 9 % 4 != 0
        with self.assertRaises(ValueError):
            GrisonV2Config(n_head=6, n_kv_head=3, n_embd=30)   # head_dim=5 odd
        with self.assertRaises(ValueError):
            GrisonV2Config(n_head=9, n_kv_head=0, n_embd=576)
        with self.assertRaises(ValueError):
            GrisonV2Config(gqa_mode="bogus")

    def test_rmsnorm_numerical_gradient_and_dtype(self):
        torch.manual_seed(0)
        norm = RMSNorm(32, eps=1e-5)
        x = torch.randn(2, 5, 32, requires_grad=True)
        out = norm(x)

        # Reference formula
        ref = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5) * norm.weight.float()
        self.assertLess((out - ref).abs().max().item(), 1e-6)
        # Also match PyTorch built-in F.rms_norm
        pt_ref = F.rms_norm(x, (32,), weight=norm.weight, eps=1e-5)
        self.assertLess((out - pt_ref).abs().max().item(), 1e-6)

        # Gradient check vs reference
        g = torch.randn_like(out)
        out.backward(g)
        gx_out = x.grad.clone()
        gw_out = norm.weight.grad.clone()

        x2 = x.detach().clone().requires_grad_(True)
        w2 = norm.weight.detach().clone().requires_grad_(True)
        pt_ref2 = F.rms_norm(x2, (32,), weight=w2, eps=1e-5)
        pt_ref2.backward(g)
        self.assertLess((gx_out - x2.grad).abs().max().item(), 1e-6)
        self.assertLess((gw_out - w2.grad).abs().max().item(), 1e-6)

        # BF16 dtype preservation (no accidental FP32 promotion)
        x_bf = torch.randn(2, 4, 32, dtype=torch.bfloat16)
        out_bf = norm(x_bf)
        self.assertEqual(out_bf.dtype, torch.bfloat16)

    def test_rope_norm_pos0_and_relative_position(self):
        torch.manual_seed(1)
        B, H, T, D = 2, 3, 16, 16
        cos, sin = precompute_rope_cache(T, D, theta=10000.0)
        q = torch.randn(B, H, T, D)
        k = torch.randn(B, H, T, D)

        # 1. Position 0 is exact identity
        q0 = apply_rotary_emb(q[:, :, :1, :], cos[:, :, :1, :], sin[:, :, :1, :])
        self.assertLess((q0 - q[:, :, :1, :]).abs().max().item(), 1e-7)

        # 2. Norm preservation at every position
        qr = apply_rotary_emb(q, cos, sin)
        norm_diff = (qr.norm(dim=-1) - q.norm(dim=-1)).abs().max().item()
        self.assertLess(norm_diff, 1e-5)

        # 3. Relative-position invariance: <RoPE(q_v, m), RoPE(k_v, n)> == <RoPE(q_v, m+s), RoPE(k_v, n+s)>
        qv = torch.randn(1, 1, 1, D)
        kv = torch.randn(1, 1, 1, D)
        m, n, s = 2, 5, 7
        qm = apply_rotary_emb(qv, cos[:, :, m : m + 1, :], sin[:, :, m : m + 1, :])
        kn = apply_rotary_emb(kv, cos[:, :, n : n + 1, :], sin[:, :, n : n + 1, :])
        qms = apply_rotary_emb(qv, cos[:, :, m + s : m + s + 1, :], sin[:, :, m + s : m + s + 1, :])
        kns = apply_rotary_emb(kv, cos[:, :, n + s : n + s + 1, :], sin[:, :, n + s : n + s + 1, :])
        d1 = (qm * kn).sum().item()
        d2 = (qms * kns).sum().item()
        self.assertLess(abs(d1 - d2), 1e-5)

    def test_swiglu_fused_vs_separate_and_gradients(self):
        torch.manual_seed(2)
        cfg_f = GrisonV2Config(n_embd=48, n_head=3, n_kv_head=3, intermediate_size=64, dropout=0.0, swiglu_fused=True)
        cfg_s = GrisonV2Config(n_embd=48, n_head=3, n_kv_head=3, intermediate_size=64, dropout=0.0, swiglu_fused=False)
        m_f = SwiGLU(cfg_f)
        m_s = SwiGLU(cfg_s)
        _copy_fused_to_separate_swiglu(m_f, m_s)

        x1 = torch.randn(2, 6, 48, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        y1 = m_f(x1)
        y2 = m_s(x2)
        self.assertLess((y1 - y2).abs().max().item(), 1e-6)

        # Direct formula check
        with torch.no_grad():
            ref = m_s.w_down(F.silu(m_s.w_gate(x2)) * m_s.w_up(x2))
            self.assertLess((y1 - ref).abs().max().item(), 1e-6)

        g = torch.randn_like(y1)
        y1.backward(g)
        y2.backward(g)
        self.assertLess((x1.grad - x2.grad).abs().max().item(), 1e-6)
        gu_grad = torch.cat((m_s.w_gate.weight.grad, m_s.w_up.weight.grad), dim=0)
        self.assertLess((m_f.w_gate_up.weight.grad - gu_grad).abs().max().item(), 1e-6)
        self.assertLess((m_f.w_down.weight.grad - m_s.w_down.weight.grad).abs().max().item(), 1e-6)

    def test_gqa_mapping_manual_native_expand_and_gradients(self):
        torch.manual_seed(3)
        cfg_man = GrisonV2Config(
            vocab_size=64, block_size=16, n_layer=1, n_head=9, n_kv_head=3,
            n_embd=144, intermediate_size=192, dropout=0.0, use_sdpa=False,
        )
        cfg_exp = GrisonV2Config(**{**asdict(cfg_man), "use_sdpa": True, "gqa_mode": "expand"})
        cfg_nat = GrisonV2Config(**{**asdict(cfg_man), "use_sdpa": True, "gqa_mode": "native"})

        a_man = V2CausalSelfAttention(cfg_man)
        a_exp = V2CausalSelfAttention(cfg_exp)
        a_nat = V2CausalSelfAttention(cfg_nat)
        a_exp.load_state_dict(a_man.state_dict(), strict=True)
        a_nat.load_state_dict(a_man.state_dict(), strict=True)

        # Unequal QKV dims: 144 -> 144 + 2*(3*16) = 240
        self.assertEqual(a_man.qkv_proj.out_features, 144 + 48 + 48)
        cos, sin = precompute_rope_cache(16, 16, theta=10000.0)
        x_base = torch.randn(2, 12, 144)

        # Independent explicit head-by-head reference (kv_h = q_h // 3, NO repeat_interleave)
        with torch.no_grad():
            qkv = a_man.qkv_proj(x_base)
            q, k, v = qkv.split((144, 48, 48), dim=-1)
            q = apply_rotary_emb(q.view(2, 12, 9, 16).transpose(1, 2), cos[:, :, :12, :], sin[:, :, :12, :])
            k = apply_rotary_emb(k.view(2, 12, 3, 16).transpose(1, 2), cos[:, :, :12, :], sin[:, :, :12, :])
            v = v.view(2, 12, 3, 16).transpose(1, 2)
            mask = torch.tril(torch.ones(12, 12, dtype=torch.bool))
            heads = []
            for qh in range(9):
                kvh = qh // 3
                att = (q[:, qh] @ k[:, kvh].transpose(-2, -1)) / math.sqrt(16)
                att = att.masked_fill(~mask, float("-inf"))
                att = F.softmax(att, dim=-1)
                heads.append(att @ v[:, kvh])
            ref_y = torch.stack(heads, dim=1).transpose(1, 2).contiguous().view(2, 12, 144)
            ref_out = a_man.o_proj(ref_y)

        # Forward + backward agreement across manual, expanded SDPA, and native SDPA
        outs, x_grads, qkv_grads = [], [], []
        for mod in (a_man, a_exp, a_nat):
            xi = x_base.clone().requires_grad_(True)
            yi = mod(xi, cos[:, :, :12, :], sin[:, :, :12, :])
            outs.append(yi)
            yi.sum().backward()
            x_grads.append(xi.grad)
            qkv_grads.append(mod.qkv_proj.weight.grad)

        self.assertLess((outs[0] - ref_out).abs().max().item(), 1e-5)
        self.assertLess((outs[0] - outs[1]).abs().max().item(), 1e-5)
        self.assertLess((outs[1] - outs[2]).abs().max().item(), 1e-5)
        self.assertLess((x_grads[0] - x_grads[1]).abs().max().item(), 1e-5)
        self.assertLess((x_grads[1] - x_grads[2]).abs().max().item(), 1e-5)
        # Ensure shared K/V head gradient accumulation matches exactly
        self.assertLess((qkv_grads[0] - qkv_grads[1]).abs().max().item(), 1e-5)
        self.assertLess((qkv_grads[1] - qkv_grads[2]).abs().max().item(), 1e-5)

    def test_causal_tying_last_token_zero_dropout_and_pos_offset(self):
        torch.manual_seed(4)
        for n_kv in (9, 3):
            cfg = GrisonV2Config(
                vocab_size=64, block_size=24, n_layer=2, n_head=9, n_kv_head=n_kv,
                n_embd=144, intermediate_size=192, dropout=0.0, use_sdpa=True,
            )
            m = GrisonV2(cfg)
            # Zero dropout leaves train() == eval() identically
            x = torch.randint(0, 64, (2, 16))
            m.train()
            l_train, _ = m(x)
            m.eval()
            l_eval, _ = m(x)
            self.assertEqual((l_train - l_eval).abs().max().item(), 0.0)

            # Tied weights share storage & object identity
            self.assertIs(m.token_emb.weight, m.lm_head.weight)

            # Causal invariance
            cut = 9
            x_mod = x.clone()
            x_mod[:, cut:] = (x_mod[:, cut:] + 13) % 64
            l1, _ = m(x)
            l2, _ = m(x_mod)
            self.assertEqual((l1[:, :cut, :] - l2[:, :cut, :]).abs().max().item(), 0.0)

            # full vs last_token_only
            l_last, _ = m(x, last_token_only=True)
            self.assertEqual(l_last.shape, (2, 1, 64))
            self.assertLess((l_last - l1[:, -1:, :]).abs().max().item(), 1e-5)

            # pos_offset bounds check
            with self.assertRaises(ValueError):
                m(x, pos_offset=10)  # 10 + 16 = 26 > 24

    def test_manual_vs_sdpa_full_model_mha_and_gqa(self):
        torch.manual_seed(5)
        x = torch.randint(0, 64, (2, 12))
        for n_kv in (9, 3):
            cfg_m = GrisonV2Config(
                vocab_size=64, block_size=16, n_layer=2, n_head=9, n_kv_head=n_kv,
                n_embd=144, intermediate_size=192, dropout=0.0, use_sdpa=False,
            )
            cfg_s = GrisonV2Config(**{**asdict(cfg_m), "use_sdpa": True})
            mm = GrisonV2(cfg_m).eval()
            ms = GrisonV2(cfg_s).eval()
            ms.load_state_dict(mm.state_dict(), strict=True)
            with torch.inference_mode():
                lm, _ = mm(x)
                ls, _ = ms(x)
            self.assertLess((lm - ls).abs().max().item(), 1e-5)

    def test_checkpoint_roundtrip_strict_gqa_compat_and_tok_mismatch(self):
        cfg = GrisonV2Config(
            vocab_size=64, block_size=16, n_layer=2, n_head=9, n_kv_head=3,
            n_embd=144, intermediate_size=192, dropout=0.0, use_sdpa=True,
        )
        m = GrisonV2(cfg).eval()
        opt = make_optimizer(m, 1e-3)
        meta = _base_v2_meta(cfg)
        x = torch.randint(0, 64, (2, 10))
        with torch.inference_mode():
            ref_logits, _ = m(x)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            tr_p = d / "train.pt"
            inf_p = d / "infer.pt"
            save_checkpoint(
                tr_p, m, opt, 4, 10, np.arange(20), 8, meta, [], 2.0,
                {"attempted_updates": 4, "successful_updates": 4, "skipped_updates": 0, "consecutive_skips": 0, "tokens_consumed": 64},
                {"train_seconds": 1.0, "eval_seconds": 0.1, "save_seconds": 0.1, "job_seconds": 1.2},
                "v2-uuid",
            )
            ckpt = torch.load(tr_p, map_location="cpu", weights_only=False)
            verify_resume_compat(ckpt, meta, cfg)

            # Mutating n_kv_head or intermediate_size MUST fail resume compat
            for bad_field, bad_val in (("n_kv_head", 9), ("intermediate_size", 256)):
                bad_cfg = GrisonV2Config(**{**asdict(cfg), bad_field: bad_val})
                bad_meta = {**meta, bad_field: bad_val}
                with self.assertRaises(ValueError):
                    verify_resume_compat(ckpt, bad_meta, bad_cfg)

            export_inference_checkpoint(ckpt, inf_p)
            inf_ck, inf_cfg, inf_model = load_inference_checkpoint(inf_p, "cpu")
            self.assertEqual(inf_cfg.architecture, "grison_v2")
            self.assertEqual(inf_cfg.n_kv_head, 3)
            self.assertEqual(inf_ck["meta"]["n_kv_head"], 3)
            with torch.inference_mode():
                loaded_logits, _ = inf_model(x)
            self.assertEqual((ref_logits - loaded_logits).abs().max().item(), 0.0)

        # Tokenizer SHA mismatch rejection
        tok_path = ROOT / "data" / "english_v2" / "tokenizers" / "bpe_v2_16k.json"
        if tok_path.is_file():
            with self.assertRaises(ValueError):
                verify_tokenizer_file(tok_path, expected_sha256="0" * 64)

    def test_bf16_finite_forward_backward_cuda(self):
        if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
            self.skipTest("CUDA BF16 not available")
        for n_kv in (9, 3):
            cfg = GrisonV2Config(
                vocab_size=128, block_size=32, n_layer=2, n_head=9, n_kv_head=n_kv,
                n_embd=144, intermediate_size=192, dropout=0.0, use_sdpa=True,
            )
            m = GrisonV2(cfg).cuda()
            x = torch.randint(0, 128, (2, 32), device="cuda")
            y = torch.randint(0, 128, (2, 32), device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, loss = m(x, y)
            self.assertTrue(bool(torch.isfinite(logits).all().item()))
            self.assertTrue(bool(torch.isfinite(loss).item()))
            loss.backward()
            for p in m.parameters():
                if p.grad is not None:
                    self.assertTrue(bool(torch.isfinite(p.grad).all().item()))

    def test_legacy_exp017_compatibility(self):
        ckpt_path = ROOT / "checkpoints" / "EXP-017_infer.pt"
        data_dir = ROOT / "data" / "english_v2" / "16k"
        if not (ckpt_path.is_file() and (data_dir / "manifest.json").is_file()):
            self.skipTest("EXP-017 checkpoint or english_v2 data not present")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt, cfg, model = load_inference_checkpoint(ckpt_path, device)
        self.assertEqual(cfg.n_layer, 12)
        self.assertEqual(cfg.n_embd, 512)
        self.assertEqual(model.count_parameters(), 46_425_088)
        res = evaluate_bpb(model, data_dir, split="val", batch_size=16, device=device, precision="fp32")
        self.assertAlmostEqual(res["bpb"], 1.154544, places=3)

    def test_eval_v2_1_unique_ids_and_arithmetic_rank_balance(self):
        v21_path = ROOT / "evals" / "grison_eval_v2_1_dev.json"
        if not v21_path.is_file():
            self.skipTest("grison_eval_v2_1_dev.json not present")
        items = json.loads(v21_path.read_text(encoding="utf-8"))
        self.assertEqual(len(items), 200)
        self.assertEqual(len({it["id"] for it in items}), 200)
        pos_counts = [0, 0, 0, 0]
        arith_ranks = [0, 0, 0, 0]
        for it in items:
            ans = int(it["answer"])
            pos_counts[ans] += 1
            if it["category"] == "arithmetic":
                nums = [float(c.strip()) for c in it["choices"]]
                sorted_nums = sorted(nums)
                arith_ranks[sorted_nums.index(nums[ans])] += 1
        self.assertEqual(pos_counts, [50, 50, 50, 50])
        self.assertEqual(arith_ranks, [5, 5, 5, 5])

    def test_bf16_resid_and_loss_only_parity_and_master_weights(self):
        cfg = GrisonV2Config(
            vocab_size=128, block_size=32, n_layer=2, n_head=9, n_kv_head=3,
            n_embd=144, intermediate_size=192, dropout=0.0, use_sdpa=True,
        )
        # CPU exact parity for loss_only + bf16_resid no-op without CUDA autocast
        torch.manual_seed(7)
        m = GrisonV2(cfg)
        x = torch.randint(0, 128, (2, 32))
        y = torch.randint(0, 128, (2, 32))
        _, loss_ref = m(x, y)
        logits_none, loss_only = m(x, y, bf16_resid=True, loss_only=True)
        self.assertIsNone(logits_none)
        self.assertEqual((loss_ref - loss_only).abs().item(), 0.0)
        for p in m.parameters():
            self.assertEqual(p.dtype, torch.float32)

        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            mc = GrisonV2(cfg).cuda()
            mc.load_state_dict(m.state_dict())
            xc, yc = x.cuda(), y.cuda()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, l_ref = mc(xc, yc)
            l_ref.backward()
            g_ref = [p.grad.detach().clone() for p in mc.parameters()]
            mc.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, l_opt = mc(xc, yc, bf16_resid=True, loss_only=True)
            self.assertIsNone(lg)
            l_opt.backward()
            g_opt = [p.grad.detach().clone() for p in mc.parameters()]
            self.assertLess(abs(l_ref.item() - l_opt.item()), 1e-2)
            self.assertLess(max((a - b).abs().max().item() for a, b in zip(g_ref, g_opt)), 5e-2)
            for p in mc.parameters():
                self.assertEqual(p.dtype, torch.float32)

    def test_pg_weight_decay_and_resume_mismatch(self):
        cfg = GrisonV2Config(
            vocab_size=64, block_size=16, n_layer=1, n_head=4, n_kv_head=2,
            n_embd=32, intermediate_size=64, dropout=0.0, use_sdpa=False,
        )
        m = GrisonV2(cfg)
        opt_u = make_optimizer(m, 1e-3, weight_decay=0.1, pg_weight_decay=False)
        self.assertEqual(len(opt_u.param_groups), 1)
        self.assertEqual(opt_u.param_groups[0]["weight_decay"], 0.1)

        opt_pg = make_optimizer(m, 1e-3, weight_decay=0.1, pg_weight_decay=True)
        self.assertEqual(len(opt_pg.param_groups), 2)
        self.assertEqual(opt_pg.param_groups[0]["weight_decay"], 0.1)
        self.assertEqual(opt_pg.param_groups[1]["weight_decay"], 0.0)
        self.assertTrue(all(p.ndim >= 2 for p in opt_pg.param_groups[0]["params"]))
        self.assertTrue(all(p.ndim < 2 for p in opt_pg.param_groups[1]["params"]))

        meta_u = _base_v2_meta(cfg)
        meta_pg = {**meta_u, "optimizer_type": "AdamW_pgwd"}
        ckpt = {
            "checkpoint_format_version": 2,
            "config": asdict(cfg),
            "meta": meta_u,
            "total_updates": 10,
            "step": 0,
            "block_order": np.arange(20),
            "cursor": 0,
        }
        with self.assertRaises(ValueError):
            verify_resume_compat(ckpt, meta_pg, cfg)

    def test_compile_fallback_and_partial_batch_eager_path(self):
        cfg = GrisonV2Config(
            vocab_size=64, block_size=16, n_layer=1, n_head=4, n_kv_head=2,
            n_embd=32, intermediate_size=64, dropout=0.0, use_sdpa=False,
        )
        m = GrisonV2(cfg)
        fn, status = maybe_compile_loss_fn(m, enabled=True, bf16_resid=True, device="cpu")
        self.assertIsNone(fn)
        self.assertEqual(status, "eager_fallback_no_cuda")

        class _DummyLoader:
            block_size = 16
            def get_batch(self, bids):
                n = len(bids)
                return torch.randint(0, 64, (n, 16)), torch.randint(0, 64, (n, 16))

        calls = []
        def _fake_compiled(bx, by):
            calls.append(bx.shape[0])
            _, loss = m(bx, by, loss_only=True)
            return loss

        opt = make_optimizer(m, 1e-3)
        _, _, ok, n_toks = run_optimizer_update(
            m, opt, _DummyLoader(), np.array([0, 1, 2]), microbatch=2,
            lr=1e-3, grad_clip=1.0, use_bf16=False, device="cpu",
            loss_only=True, compiled_loss_fn=_fake_compiled,
        )
        self.assertTrue(ok)
        self.assertEqual(n_toks, 48)
        # Only the full microbatch (size 2) hits compiled_loss_fn; partial tail (size 1) uses eager model.
        self.assertEqual(calls, [2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
