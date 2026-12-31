"""Shared BPE text generation / sampling logic used by training samples and chat CLI."""

import time

import torch
from tokenizers import Tokenizer


@torch.inference_mode()
def generate_completion_with_stats(
    model: torch.nn.Module,
    tok: Tokenizer,
    prompt: str,
    eos_id: int,
    device: str,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 1.0,
    rep_penalty: float = 1.0,
    greedy: bool = False,
    ban_token_ids: tuple[int, ...] = (),
    seed: int | None = None,
) -> tuple[str, dict]:
    """Autoregressive generation with last-token-only lm_head projection and isolated RNG."""
    was_training = model.training
    model.eval()
    gen = None
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

    t0 = time.perf_counter()
    ttft = None
    generated_count = 0
    truncated = False

    try:
        ids = tok.encode(prompt, add_special_tokens=False).ids
        if not ids:
            ids = [eos_id]
        prompt_tokens = len(ids)
        if prompt_tokens > model.config.block_size:
            truncated = True
            ids = ids[-model.config.block_size :]
        idx = torch.tensor([ids], dtype=torch.long, device=device)

        for step in range(max_new_tokens):
            idx_cond = idx[:, -model.config.block_size :]
            logits, _ = model(idx_cond, last_token_only=True)
            next_logits = logits[:, -1, :].float()

            if rep_penalty != 1.0:
                seen = idx[0].unique()
                vals = next_logits[0, seen]
                next_logits[0, seen] = torch.where(vals < 0, vals * rep_penalty, vals / rep_penalty)

            if ban_token_ids:
                for bid in ban_token_ids:
                    if 0 <= bid < next_logits.size(-1):
                        next_logits[:, bid] = float("-inf")

            if greedy:
                next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / max(temperature, 1e-5)
                if top_k > 0:
                    v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                    next_logits[next_logits < v[:, [-1]]] = float("-inf")
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                    cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    remove = cum_probs > top_p
                    remove[..., 1:] = remove[..., :-1].clone()
                    remove[..., 0] = False
                    sorted_logits[remove] = float("-inf")
                    next_logits = torch.zeros_like(next_logits).scatter(-1, sorted_indices, sorted_logits)
                probs = torch.softmax(next_logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1, generator=gen)

            if ttft is None:
                if device == "cuda":
                    torch.cuda.synchronize()
                ttft = time.perf_counter() - t0

            if int(next_id.item()) == eos_id:
                break
            idx = torch.cat((idx, next_id), dim=1)
            generated_count += 1

        total_s = time.perf_counter() - t0
        text = tok.decode(idx[0].tolist(), skip_special_tokens=False)
        stats = {
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_count,
            "truncated": truncated,
            "ttft_ms": (ttft or total_s) * 1000.0,
            "tok_per_sec": generated_count / max(total_s, 1e-6),
        }
        return text, stats
    finally:
        model.train(was_training)


def generate_completion(*args, **kwargs) -> str:
    text, _ = generate_completion_with_stats(*args, **kwargs)
    return text
