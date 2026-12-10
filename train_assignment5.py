"""Module 9 Class Activity + Assignment 5: GPT-2 question answering, then RL post-training for an answer format.

    python train_assignment5.py --stage sft        # Module 9: fine-tune GPT-2 on SQuAD      -> model/gpt2_squad
    python train_assignment5.py --stage coldstart  # 16 formatted examples (cold start, as in DeepSeek-R1) -> model/gpt2_coldstart
    python train_assignment5.py --stage rl         # policy-gradient post-training             -> model/gpt2_squad_rl
    python train_assignment5.py --stage eval       # compare the three models                  -> model/a5_eval.json
    python train_assignment5.py                    # all stages

Each stage saves its result, so a stage that is already done is skipped. Metrics go to model/a5_*.json.
"""
import argparse
import copy
import json
import os
import random
import time

import helper_lib  # noqa: F401  (OpenMP workaround before torch is imported)
import torch

from helper_lib.llm import (PREFIX, SUFFIX, evaluate_format, format_reward, formatted_answer, load_model,
                            load_squad, prompt_text, rl_step, sft_train)

SFT_DIR, COLD_DIR, RL_DIR = "model/gpt2_squad", "model/gpt2_coldstart", "model/gpt2_squad_rl"
device = "cpu"


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


def stage_sft(n_train):
    if os.path.exists(SFT_DIR):
        print("SFT model exists, skipping"); return
    model, tok = load_model()
    train = load_squad(n=n_train)
    print(f"Fine-tuning GPT-2 on {len(train)} SQuAD examples (1 epoch, AdamW lr 5e-5)")
    t0 = time.time()
    losses = sft_train(model, tok, train, epochs=1, lr=5e-5, batch_size=8, device=device)
    model.save_pretrained(SFT_DIR); tok.save_pretrained(SFT_DIR)
    save_json("model/a5_sft_history.json", {"loss": losses, "minutes": (time.time() - t0) / 60, "n_train": len(train)})
    print(f"Saved {SFT_DIR} ({(time.time() - t0) / 60:.1f} min)")


@torch.no_grad()
def sampled_format_rate(model, tok, examples, group_size=8):
    """Sample G answers per prompt (as RL does) and report how often the format appears at all."""
    scores = {"prefix": [], "suffix": [], "format": []}
    for ex in examples:
        enc = tok(prompt_text(ex["context"], ex["question"]), return_tensors="pt")
        out = model.generate(enc.input_ids.repeat(group_size, 1), attention_mask=enc.attention_mask.repeat(group_size, 1),
                             do_sample=True, top_k=0, max_new_tokens=40, pad_token_id=tok.eos_token_id)
        for seq in out[:, enc.input_ids.shape[1]:]:
            text = tok.decode(seq, skip_special_tokens=True).strip()
            _, parts = format_reward(text, ex["all_answers"])
            scores["prefix"].append(parts["prefix"]); scores["suffix"].append(parts["suffix"])
            scores["format"].append(float(parts["prefix"] == 1 and parts["suffix"] == 1))
    return {k: sum(v) / len(v) for k, v in scores.items()}


def stage_coldstart(n_cold, cold_epochs):
    if os.path.exists(COLD_DIR):
        print("Cold-start model exists, skipping"); return
    model, tok = load_model(SFT_DIR)
    probe = load_squad(n=40, seed=123)
    torch.manual_seed(0)
    before = sampled_format_rate(model, tok, probe[:20])
    print("SFT model, sampled:", before)
    # A handful of demonstrations of the format (different examples from the RL prompts)
    cold = load_squad(n=n_cold, seed=7)
    # loss on the response tokens only; a few passes over the 16 examples (2 batches each)
    sft_train(model, tok, cold, epochs=cold_epochs, lr=5e-5, batch_size=8, device=device,
              target_fn=lambda ex: " " + formatted_answer(ex["answer"]), log_every=0, mask_prompt=True)
    torch.manual_seed(0)
    after = sampled_format_rate(model, tok, probe[:20])
    print("Cold-start model, sampled:", after)
    model.save_pretrained(COLD_DIR); tok.save_pretrained(COLD_DIR)
    save_json("model/a5_coldstart.json", {"n_examples": n_cold, "epochs": cold_epochs, "sft_sampled": before, "coldstart_sampled": after})


def stage_rl(steps, prompts_per_step, group_size, lr, kl_coef):
    if os.path.exists(RL_DIR):
        print("RL model exists, skipping"); return
    policy, tok = load_model(COLD_DIR)
    ref_model, _ = load_model(COLD_DIR)
    ref_model.eval().requires_grad_(False)
    policy.eval()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)
    prompts = load_squad(n=steps * prompts_per_step, seed=2026)
    history = []
    t0 = time.time()
    for step in range(steps):
        batch = prompts[step * prompts_per_step:(step + 1) * prompts_per_step]
        s = rl_step(policy, ref_model, tok, batch, optimizer, group_size=group_size, kl_coef=kl_coef, device=device)
        history.append(s)
        print(f"step {step + 1:3d}/{steps} | reward {s['reward']:.2f} | prefix {s['prefix']:.2f} | suffix {s['suffix']:.2f} "
              f"| answer {s['answer']:.2f} | format {s['format']:.2f} | kl {s['kl']:.3f} | {(time.time() - t0) / 60:.1f} min",
              flush=True)
    policy.save_pretrained(RL_DIR); tok.save_pretrained(RL_DIR)
    save_json("model/a5_rl_history.json", {"steps": history, "minutes": (time.time() - t0) / 60,
                                           "config": {"prompts_per_step": prompts_per_step, "group_size": group_size,
                                                      "lr": lr, "kl_coef": kl_coef, "prefix": PREFIX, "suffix": SUFFIX}})
    print(f"Saved {RL_DIR}")


def stage_eval(n_eval):
    val = load_squad(split="validation", n=n_eval, seed=1)
    results, samples = {}, {}
    for name, path in [("sft", SFT_DIR), ("coldstart", COLD_DIR), ("rl", RL_DIR)]:
        model, tok = load_model(path)
        metrics, outputs = evaluate_format(model, tok, val, device=device)   # greedy decoding, as the API does
        results[name] = metrics
        samples[name] = outputs[:8]
        print(name, metrics, flush=True)
    save_json("model/a5_eval.json", {"n_eval": len(val), "results": results, "samples": samples,
                                     "questions": [{"question": ex["question"], "answer": ex["answer"]} for ex in val[:8]]})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["sft", "coldstart", "rl", "eval", "all"], default="all")
    p.add_argument("--n-train", type=int, default=2000)
    p.add_argument("--n-cold", type=int, default=16)
    p.add_argument("--cold-epochs", type=int, default=5)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--prompts-per-step", type=int, default=4)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--kl-coef", type=float, default=0.05)
    p.add_argument("--n-eval", type=int, default=100)
    a = p.parse_args()
    random.seed(0); torch.manual_seed(0)
    if a.stage in ("sft", "all"): stage_sft(a.n_train)
    if a.stage in ("coldstart", "all"): stage_coldstart(a.n_cold, a.cold_epochs)
    if a.stage in ("rl", "all"): stage_rl(a.steps, a.prompts_per_step, a.group_size, a.lr, a.kl_coef)
    if a.stage in ("eval", "all"): stage_eval(a.n_eval)
