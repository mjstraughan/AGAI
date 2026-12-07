import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import copy
    import math
    from pathlib import Path
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    return F, Path, copy, device, math, nn, torch


@app.cell
def _():
    # Minimal word vocabulary (<PAD>=0, <UNK>=1)
    corpus_words = [
        "<PAD>", "<UNK>", "answer", "summary", "detail", "the", "a", "is", "are",
        "in", "on", "to", "for", "of", "and", "with", "model", "format", "output",
        "result", "step", "one", "two", "clear", "concise", "data", "training",
        "reward", "policy", "token", "tokens", "response", "text", "system",
    ]
    vocab = {w: i for i, w in enumerate(corpus_words)}
    inv_vocab = {i: w for w, i in vocab.items()}

    def encode(text, vocab_map, unk_id=1):
        return [vocab_map.get(tok.lower(), unk_id) for tok in text.strip().split()] or [unk_id]

    def decode(token_ids, id_to_word):
        return " ".join(id_to_word.get(int(t), "<UNK>") for t in token_ids)

    return corpus_words, decode, encode, inv_vocab, vocab


@app.cell
def _(math, nn, torch):
    class CausalSelfAttention(nn.Module):
        def __init__(self, d_model, n_heads, max_seq_len=128):
            super().__init__()
            assert d_model % n_heads == 0
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.proj = nn.Linear(d_model, d_model)
            mask = torch.tril(torch.ones(max_seq_len, max_seq_len)).view(1, 1, max_seq_len, max_seq_len)
            self.register_buffer("mask", mask)

        def forward(self, x):
            B, T, C = x.shape
            qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
            probs = torch.softmax(att, dim=-1)
            out = (probs @ v).transpose(1, 2).contiguous().view(B, T, C)
            return self.proj(out)


    class MiniGPTBlock(nn.Module):
        def __init__(self, d_model, n_heads, max_seq_len=128):
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len)
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = nn.Sequential(
                nn.Linear(d_model, 4 * d_model),
                nn.GELU(),
                nn.Linear(4 * d_model, d_model),
            )

        def forward(self, x):
            x = x + self.attn(self.ln1(x))
            x = x + self.mlp(self.ln2(x))
            return x


    class MiniGPT(nn.Module):
        def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=2, max_seq_len=128):
            super().__init__()
            self.max_seq_len = max_seq_len
            self.tok_emb = nn.Embedding(vocab_size, d_model)
            self.pos_emb = nn.Embedding(max_seq_len, d_model)
            self.blocks = nn.ModuleList(
                [MiniGPTBlock(d_model, n_heads, max_seq_len) for _ in range(n_layers)]
            )
            self.ln_f = nn.LayerNorm(d_model)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        def forward(self, idx):
            B, T = idx.shape
            if T > self.max_seq_len:
                idx = idx[:, -self.max_seq_len:]
                T = idx.shape[1]
            pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
            x = self.tok_emb(idx) + self.pos_emb(pos)
            for block in self.blocks:
                x = block(x)
            logits = self.lm_head(self.ln_f(x))
            return logits, None

    return CausalSelfAttention, MiniGPT, MiniGPTBlock


@app.cell
def _(MiniGPT, copy, device, torch, vocab):
    model = MiniGPT(vocab_size=len(vocab), d_model=128, n_heads=4, n_layers=2).to(device)

    def format_reward_fn(token_ids, id_to_word, required_prefix="answer", min_len=6, max_len=24):
        words = [id_to_word.get(int(t), "<UNK>") for t in token_ids]
        reward = 0.0
        if words and words[0] == required_prefix:
            reward += 2.0
        else:
            reward -= 1.0

        content = [w for w in words if w not in ("<PAD>", "<UNK>")]
        if min_len <= len(content) <= max_len:
            reward += 1.0
        elif len(content) < min_len:
            reward -= 0.5

        if content:
            reward += len(set(content)) / len(content)
        return reward

    def rollout(policy_model, prompt_ids, max_new_tokens=16, temperature=1.0, pad_id=0, unk_id=1):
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
            tok = action.item()
            seq.append(tok)
            if tok == pad_id:
                break

        return seq, seq[prompt_len:], torch.stack(log_probs)

    def kl_divergence_completion(policy_model, ref_model, full_ids, start_idx, unk_id=1):
        if start_idx >= len(full_ids):
            return torch.tensor(0.0, device=device)
        x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
        targets = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)

        p_logits, _ = policy_model(x)
        with torch.no_grad():
            r_logits, _ = ref_model(x)

        p_logits[:, :, unk_id] = -1e9
        r_logits[:, :, unk_id] = -1e9

        p_lp = torch.log_softmax(p_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        r_lp = torch.log_softmax(r_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)

        pos = max(start_idx - 1, 0)
        return torch.clamp((p_lp[:, pos:] - r_lp[:, pos:]).mean(), min=0.0)

    def train_rl(policy_model, prompts, epochs=8, lr=2e-4, kl_coef=0.05, max_new_tokens=16):
        ref_model = copy.deepcopy(policy_model)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

        optimizer = torch.optim.Adam(policy_model.parameters(), lr=lr)
        baseline = None

        for epoch in range(epochs):
            rewards = []
            for prompt in prompts:
                p_ids = [vocab.get(w.lower(), 1) for w in prompt.strip().split()] or [1]
                full_ids, comp_ids, log_probs = rollout(policy_model, p_ids, max_new_tokens=max_new_tokens)
                r_raw = format_reward_fn(comp_ids, {i: w for w, i in vocab.items()})
                kl = kl_divergence_completion(policy_model, ref_model, full_ids, len(p_ids))
                r_shaped = r_raw - kl_coef * kl.item()

                baseline = r_shaped if baseline is None else 0.9 * baseline + 0.1 * r_shaped
                advantage = r_shaped - baseline

                loss = -(advantage * log_probs.sum()) + kl_coef * kl
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0)
                optimizer.step()
                rewards.append(r_raw)

            print(f"Epoch {epoch + 1}/{epochs} | mean_format_reward={sum(rewards)/len(rewards):.3f} | baseline={baseline:.3f}")

        return policy_model

    return format_reward_fn, kl_divergence_completion, model, rollout, train_rl


@app.cell
def _(Path, decode, device, encode, inv_vocab, model, torch, train_rl, vocab):
    sample_prompts = [
        "model format",
        "data training",
        "reward policy",
        "clear response",
    ]
    tuned_model = train_rl(model, sample_prompts, epochs=8, lr=2e-4, kl_coef=0.05)

    ckpt_path = Path(__file__).resolve().parent / "gpt_rl_formatted.pt" if "__file__" in globals() else Path("gpt_rl_formatted.pt")
    torch.save(tuned_model.state_dict(), ckpt_path)

    tuned_model.eval()
    with torch.no_grad():
        test_ids = encode("model format", vocab)
        for _ in range(14):
            logits, _ = tuned_model(torch.tensor([test_ids], dtype=torch.long, device=device))
            next_tok = torch.argmax(logits[0, -1]).item()
            test_ids.append(next_tok)
    print("Sample output:", decode(test_ids, inv_vocab))
    return ckpt_path, sample_prompts, test_ids, tuned_model


if __name__ == "__main__":
    app.run()