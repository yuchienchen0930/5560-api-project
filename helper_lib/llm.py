"""GPT-2 question answering (Module 9 Class Activity) and RL post-training for an answer format (Assignment 5).

Module 9: fine-tune openai-community/gpt2 on SQuAD with the template
    Context: ... \nQuestion: ... \nAnswer: <answer><eos>

Assignment 5: post-train that model with reinforcement learning so that every answer
    starts with "That is a great question." and ends with "Let me know if you have any other questions."
using a rule-based (verifiable) reward and a group-relative policy gradient (GRPO-style REINFORCE,
the algorithm of the Module 11 activity), with a KL penalty that keeps the policy close to the SFT model.
"""
import math
import os
import random
import re

import pandas as pd
import torch
import torch.nn.functional as F

BASE_MODEL = "openai-community/gpt2"
SQUAD_URL = "https://huggingface.co/datasets/rajpurkar/squad/resolve/main/plain_text/{split}-00000-of-00001.parquet"

PREFIX = "That is a great question."
SUFFIX = "Let me know if you have any other questions."


# ---------------------------------------------------------------- data

def prompt_text(context, question):
    return f"Context: {context}\nQuestion: {question}\nAnswer:"


def formatted_answer(answer):
    """The target format used for the reward (and for the small cold-start set)."""
    return f"{PREFIX} The answer is {answer}. {SUFFIX}"


def load_squad(data_dir="data/squad", split="train", n=None, max_context_chars=600, seed=0):
    """SQuAD as a list of dicts {context, question, answer}; short contexts keep training fast on a CPU."""
    path = os.path.join(data_dir, f"{split}.parquet")
    if not os.path.exists(path):
        os.makedirs(data_dir, exist_ok=True)
        import urllib.request
        urllib.request.urlretrieve(SQUAD_URL.format(split=split), path)
    df = pd.read_parquet(path)
    df = df[df.context.str.len() <= max_context_chars]
    rows = [{"context": r.context, "question": r.question.strip(), "answer": r.answers["text"][0].strip(),
             "all_answers": [a.strip() for a in r.answers["text"]]} for r in df.itertuples()]
    random.Random(seed).shuffle(rows)
    return rows[:n] if n else rows


def load_model(path_or_name=BASE_MODEL, device="cpu"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path_or_name)
    tok.pad_token = tok.eos_token          # GPT-2 has no pad token
    model = AutoModelForCausalLM.from_pretrained(path_or_name).to(device)
    model.config.pad_token_id = tok.eos_token_id
    return model, tok


# ---------------------------------------------------------------- supervised fine-tuning (Module 9)

def encode_sft(tok, examples, target_fn=lambda ex: " " + ex["answer"], max_length=256, mask_prompt=False):
    """Prompt + target + <eos>. Labels = input ids, with -100 on padding (as in the class activity).
    mask_prompt=True also puts -100 on the prompt, so the loss covers only the response tokens."""
    texts = [prompt_text(ex["context"], ex["question"]) + target_fn(ex) + tok.eos_token for ex in examples]
    enc = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    labels = enc.input_ids.clone()
    labels[enc.attention_mask == 0] = -100
    # padding uses the eos id, so put back the label of the real <eos> that ends each text
    lengths = enc.attention_mask.sum(1)
    labels[torch.arange(len(texts)), lengths - 1] = enc.input_ids[torch.arange(len(texts)), lengths - 1]
    if mask_prompt:
        for i, ex in enumerate(examples):
            n_prompt = len(tok(prompt_text(ex["context"], ex["question"])).input_ids)
            labels[i, :n_prompt] = -100
    return enc.input_ids, enc.attention_mask, labels


def sft_train(model, tok, examples, epochs=1, lr=5e-5, batch_size=8, device="cpu",
              target_fn=lambda ex: " " + ex["answer"], log_every=25, mask_prompt=False):
    """Fine-tune with next-token loss (AdamW). Returns the list of batch losses."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    losses = []
    for epoch in range(epochs):
        order = list(range(len(examples)))
        random.shuffle(order)
        for b in range(0, len(order), batch_size):
            batch = [examples[i] for i in order[b:b + batch_size]]
            ids, mask, labels = encode_sft(tok, batch, target_fn, mask_prompt=mask_prompt)
            out = model(ids.to(device), attention_mask=mask.to(device), labels=labels.to(device))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad()
            losses.append(out.loss.item())
            if log_every and len(losses) % log_every == 0:
                print(f"  step {len(losses)} | loss {sum(losses[-log_every:]) / log_every:.4f}", flush=True)
    model.eval()
    return losses


@torch.no_grad()
def answer_question(model, tok, context, question, max_new_tokens=40, do_sample=False, temperature=1.0, device="cpu"):
    model.eval()
    enc = tok(prompt_text(context, question), return_tensors="pt").to(device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=do_sample,
                         temperature=temperature if do_sample else None, top_k=0 if do_sample else None,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True).strip()


# ---------------------------------------------------------------- rewards (Assignment 5)

def _words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def prefix_score(text):
    """Fraction of the words of PREFIX that the response starts with (1.0 = exact start)."""
    target, words = _words(PREFIX), _words(text)
    k = 0
    while k < len(target) and k < len(words) and words[k] == target[k]:
        k += 1
    return k / len(target)


def suffix_score(text):
    """1.0 if the response ends with SUFFIX; partial credit for the longest run of SUFFIX words at the end."""
    target, words = _words(SUFFIX), _words(text)
    best = 0
    for k in range(len(target), 0, -1):           # the response ends with the first k words of SUFFIX
        if words[-k:] == target[:k]:
            best = k
            break
    return best / len(target)


def answer_score(text, answers):
    t = text.lower()
    return float(any(a.lower() in t for a in answers))


def format_reward(text, answers, finished=True):
    """Rule-based reward: correct start (+1) + correct end (+1) + still contains the right answer (+1),
    -0.5 if the response was cut off at the token limit instead of ending with <eos>."""
    parts = {"prefix": prefix_score(text), "suffix": suffix_score(text), "answer": answer_score(text, answers),
             "eos": 0.0 if finished else -0.5}
    return sum(parts.values()), parts


def follows_format(text):
    return prefix_score(text) == 1.0 and suffix_score(text) == 1.0


# ---------------------------------------------------------------- RL post-training (GRPO-style policy gradient)

def _sequence_logprobs(model, ids, mask, prompt_len):
    """Per-token log pi(a_t | s_t) of the generated tokens (positions >= prompt_len)."""
    logits = model(ids, attention_mask=mask).logits[:, :-1]
    logp = torch.log_softmax(logits.float(), dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return logp[:, prompt_len - 1:]


def rl_step(policy, ref_model, tok, examples, optimizer, group_size=4, max_new_tokens=40,
            temperature=1.0, kl_coef=0.05, device="cpu"):
    """One policy-gradient update.

    For each prompt (state) sample a group of G responses (trajectories) from the current policy,
    score them with the rule-based reward, and use the group-relative advantage
        A_i = (r_i - mean(r)) / (std(r) + eps)          (GRPO; the baseline trick of REINFORCE)
    Loss = -A_i * mean_t log pi(a_t|s_t) + kl_coef * KL(pi || pi_ref), averaged over the batch.
    """
    eos = tok.eos_token_id
    stats = {"reward": [], "prefix": [], "suffix": [], "answer": [], "format": [], "kl": []}
    optimizer.zero_grad()
    for ex in examples:
        enc = tok(prompt_text(ex["context"], ex["question"]), return_tensors="pt").to(device)
        prompt_len = enc.input_ids.shape[1]
        policy.eval()
        with torch.no_grad():
            out = policy.generate(enc.input_ids.repeat(group_size, 1),
                                  attention_mask=enc.attention_mask.repeat(group_size, 1),
                                  do_sample=True, top_k=0, temperature=temperature,
                                  max_new_tokens=max_new_tokens, pad_token_id=eos)
        gen = out[:, prompt_len:]
        # response mask: tokens up to and including the first <eos>
        is_eos = gen == eos
        finished = is_eos.any(1)
        first_eos = torch.where(finished, is_eos.float().argmax(1), torch.full_like(finished, gen.shape[1], dtype=torch.long))
        resp_mask = (torch.arange(gen.shape[1], device=device)[None] <= first_eos[:, None]).float()
        resp_mask = resp_mask[:, :gen.shape[1]]

        rewards = []
        for i in range(group_size):
            text = tok.decode(gen[i, :first_eos[i]], skip_special_tokens=True).strip()
            r, parts = format_reward(text, ex["all_answers"], bool(finished[i]))
            rewards.append(r)
            for k in ("prefix", "suffix", "answer"):
                stats[k].append(parts[k])
            stats["format"].append(float(follows_format(text)))
        rewards = torch.tensor(rewards, device=device)
        stats["reward"] += rewards.tolist()
        adv = (rewards - rewards.mean()) / (rewards.std() + 1e-4)

        attn = torch.ones_like(out)
        attn[:, prompt_len:] = resp_mask.long()
        # eval mode = dropout off, so pi and pi_ref agree exactly at the start (gradients still flow)
        logp = _sequence_logprobs(policy, out, attn, prompt_len)
        with torch.no_grad():
            ref_logp = _sequence_logprobs(ref_model, out, attn, prompt_len)
        # k3 estimator of KL(pi || pi_ref), always >= 0
        log_ratio = ref_logp - logp
        kl = (torch.exp(log_ratio) - log_ratio - 1)
        n_tok = resp_mask.sum(1).clamp(min=1)
        pg = -(adv[:, None] * logp * resp_mask).sum(1) / n_tok
        kl_term = (kl * resp_mask).sum(1) / n_tok
        loss = (pg + kl_coef * kl_term).mean() / len(examples)
        loss.backward()
        stats["kl"].append(kl_term.mean().item())
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    optimizer.step()
    return {k: sum(v) / len(v) for k, v in stats.items()}


@torch.no_grad()
def evaluate_format(model, tok, examples, max_new_tokens=40, do_sample=False, device="cpu"):
    """Share of responses that follow the format, contain the right answer, and the mean reward."""
    fmt, ans, rew, outputs = 0, 0, 0.0, []
    for ex in examples:
        text = answer_question(model, tok, ex["context"], ex["question"], max_new_tokens, do_sample, device=device)
        r, parts = format_reward(text, ex["all_answers"], finished=True)
        fmt += follows_format(text); ans += parts["answer"]; rew += r
        outputs.append(text)
    n = len(examples)
    return {"format_rate": fmt / n, "answer_rate": ans / n, "mean_reward": rew / n}, outputs
