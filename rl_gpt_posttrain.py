import copy
import json
import math
from pathlib import Path
import torch
import torch.nn as nn

from format_spec import score_format_tokens


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_vocab() -> tuple[dict[str, int], dict[int, str]]:
    tokens = [
        "<PAD>", "<UNK>",
        "summary:", "points:", "|", "end",
        "the", "a", "an", "is", "are", "was", "were", "in", "on", "to", "for",
        "of", "and", "with", "by", "from", "as", "at", "this", "that",
        "model", "gpt", "training", "rl", "policy", "reward", "format",
        "output", "response", "text", "data", "step", "one", "two", "three",
        "clear", "fast", "stable", "aligned", "structured", "result", "check",
    ]
    vocab = {tok: idx for idx, tok in enumerate(tokens)}
    inv_vocab = {idx: tok for tok, idx in vocab.items()}
    return vocab, inv_vocab


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 128):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        causal_mask = torch.tril(torch.ones(max_seq_len, max_seq_len)).view(1, 1, max_seq_len, max_seq_len)
        self.register_buffer("causal_mask", causal_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.causal_mask[:, :, :seq_len, :seq_len] == 0, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out = (weights @ v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.proj(out)


class GPTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 128):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class Module9GPT(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 2, max_seq_len: int = 128):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([GPTBlock(d_model, n_heads, max_seq_len) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, None]:
        _, seq_len = idx.shape
        if seq_len > self.max_seq_len:
            idx = idx[:, -self.max_seq_len :]
            seq_len = idx.shape[1]
        positions = torch.arange(0, seq_len, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(positions)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        return logits, None


def encode_prompt(prompt: str, vocab: dict[str, int], unk_id: int = 1) -> list[int]:
    ids = [vocab.get(tok.lower(), unk_id) for tok in prompt.strip().split()]
    return ids if ids else [unk_id]


def decode_tokens(token_ids: list[int], inv_vocab: dict[int, str]) -> str:
    return " ".join(inv_vocab.get(int(t), "<UNK>") for t in token_ids)


def rollout_policy(
    policy_model: nn.Module,
    device: torch.device,
    prompt_ids: list[int],
    max_new_tokens: int = 20,
    temperature: float = 1.0,
    pad_id: int = 0,
    unk_id: int = 1,
) -> tuple[list[int], list[int], torch.Tensor]:
    policy_model.train()
    seq = list(prompt_ids)
    prompt_len = len(prompt_ids)
    log_probs = []

    for _ in range(max_new_tokens):
        x = torch.tensor([seq], dtype=torch.long, device=device)
        logits, _ = policy_model(x)
        next_logits = logits[0, -1].clone()
        next_logits[unk_id] = -1e9
        dist = torch.distributions.Categorical(logits=next_logits / max(temperature, 1e-6))
        action = dist.sample()
        log_probs.append(dist.log_prob(action))
        tok_id = int(action.item())
        seq.append(tok_id)
        if tok_id == pad_id:
            break

    return seq, seq[prompt_len:], torch.stack(log_probs)


def compute_kl(
    policy_model: nn.Module,
    ref_model: nn.Module,
    device: torch.device,
    full_ids: list[int],
    completion_start: int,
    unk_id: int = 1,
) -> torch.Tensor:
    if completion_start >= len(full_ids) or len(full_ids) < 2:
        return torch.tensor(0.0, device=device)

    x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    targets = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)

    pol_logits, _ = policy_model(x)
    with torch.no_grad():
        ref_logits, _ = ref_model(x)

    pol_logits[:, :, unk_id] = -1e9
    ref_logits[:, :, unk_id] = -1e9

    pol_lp = torch.log_softmax(pol_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    ref_lp = torch.log_softmax(ref_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    start_idx = max(completion_start - 1, 0)
    return torch.clamp((pol_lp[:, start_idx:] - ref_lp[:, start_idx:]).mean(), min=0.0)


def train_rl_format(
    policy_model: nn.Module,
    ref_model: nn.Module,
    device: torch.device,
    prompts: list[str],
    vocab: dict[str, int],
    inv_vocab: dict[int, str],
    epochs: int = 15,
    lr: float = 3e-4,
    kl_coef: float = 0.03,
    max_new_tokens: int = 20,
    temperature: float = 1.0,
) -> list[dict]:
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=lr)
    baseline = None
    history = []

    for epoch in range(1, epochs + 1):
        epoch_rewards = []
        epoch_compliant = []

        for prompt in prompts:
            prompt_ids = encode_prompt(prompt, vocab)
            full_ids, comp_ids, log_probs = rollout_policy(
                policy_model,
                device=device,
                prompt_ids=prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            raw_reward, info = score_format_tokens(comp_ids, inv_vocab)
            kl_val = compute_kl(policy_model, ref_model, device, full_ids, len(prompt_ids))
            shaped_reward = raw_reward - kl_coef * kl_val.item()

            baseline = shaped_reward if baseline is None else 0.85 * baseline + 0.15 * shaped_reward
            advantage = shaped_reward - baseline

            loss = -(advantage * log_probs.sum()) + kl_coef * kl_val
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0)
            optimizer.step()

            epoch_rewards.append(raw_reward)
            epoch_compliant.append(1.0 if info["compliant"] else 0.0)

        mean_reward = sum(epoch_rewards) / len(epoch_rewards)
        compliance = sum(epoch_compliant) / len(epoch_compliant)
        history.append({"epoch": epoch, "mean_reward": round(mean_reward, 3), "compliance": round(compliance, 3)})
        print(f"Epoch {epoch:02d}/{epochs:02d} | mean_reward={mean_reward:.3f} | compliance={compliance:.2f}")

    return history


def generate_greedy(
    model: nn.Module,
    device: torch.device,
    prompt: str,
    vocab: dict[str, int],
    inv_vocab: dict[int, str],
    max_new_tokens: int = 20,
    pad_id: int = 0,
    unk_id: int = 1,
) -> str:
    model.eval()
    seq = encode_prompt(prompt, vocab)
    prompt_len = len(seq)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            x = torch.tensor([seq], dtype=torch.long, device=device)
            logits, _ = model(x)
            next_logits = logits[0, -1].clone()
            next_logits[unk_id] = -1e9
            next_tok = int(torch.argmax(next_logits).item())
            seq.append(next_tok)
            if next_tok == pad_id:
                break
    return decode_tokens(seq[prompt_len:], inv_vocab)


def evaluate_models(
    base_model: nn.Module,
    rl_model: nn.Module,
    device: torch.device,
    eval_prompts: list[str],
    vocab: dict[str, int],
    inv_vocab: dict[int, str],
) -> dict:
    report = {"before_rl": [], "after_rl": []}
    for split, mdl in [("before_rl", base_model), ("after_rl", rl_model)]:
        for prompt in eval_prompts:
            comp = generate_greedy(mdl, device, prompt, vocab, inv_vocab)
            comp_ids = encode_prompt(comp, vocab)
            reward, details = score_format_tokens(comp_ids, inv_vocab)
            report[split].append({
                "prompt": prompt,
                "completion": comp,
                "reward": round(reward, 3),
                **details,
            })

    summary = {}
    for split in ("before_rl", "after_rl"):
        rows = report[split]
        n = max(len(rows), 1)
        summary[split] = {
            "avg_reward": round(sum(r["reward"] for r in rows) / n, 3),
            "compliance_rate": round(sum(1 for r in rows if r["compliant"]) / n, 3),
        }

    return {"summary": summary, "samples": report}


def main() -> None:
    torch.manual_seed(42)
    out_dir = Path(__file__).resolve().parent
    device = get_device()
    vocab, inv_vocab = build_vocab()

    base_model = Module9GPT(vocab_size=len(vocab), d_model=128, n_heads=4, n_layers=2).to(device)
    ref_model = copy.deepcopy(base_model)
    rl_model = copy.deepcopy(base_model)

    train_prompts = [
        "gpt training data",
        "policy reward check",
        "structured output text",
        "model response step",
    ]
    eval_prompts = [
        "clear structured result",
        "fast stable training",
        "aligned model output",
    ]

    history = train_rl_format(
        policy_model=rl_model,
        ref_model=ref_model,
        device=device,
        prompts=train_prompts,
        vocab=vocab,
        inv_vocab=inv_vocab,
        epochs=15,
        lr=3e-4,
        kl_coef=0.03,
        max_new_tokens=20,
    )

    eval_report = evaluate_models(base_model, rl_model, device, eval_prompts, vocab, inv_vocab)
    eval_report["training_history"] = history

    ckpt_path = out_dir / "gpt_rl_formatted.pt"
    report_path = out_dir / "rl_eval_summary.json"
    torch.save(rl_model.state_dict(), ckpt_path)
    report_path.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")

    print("Before RL:", eval_report["summary"]["before_rl"])
    print("After RL: ", eval_report["summary"]["after_rl"])
    print(f"Saved checkpoint to {ckpt_path}")
    print(f"Saved evaluation summary to {report_path}")


if __name__ == "__main__":
    main()