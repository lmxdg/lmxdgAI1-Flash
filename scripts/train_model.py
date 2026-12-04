#!/usr/bin/env python3
"""Train lmxdgAI1-Flash ~0.05B Llama model, CPU friendly."""
import argparse
import json
import math
import os
import random
import time

import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast, LlamaConfig, LlamaForCausalLM

WORK = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(WORK, "data", "train.jsonl")
TOK_JSON = os.path.join(WORK, "tokenizer", "tokenizer.json")
MODEL_DIR = os.path.join(WORK, "hf_model")

torch.set_num_threads(5)
random.seed(42)
torch.manual_seed(42)

# ---- model sizing: target ~0.05B params ----
VOCAB = 2492
HIDDEN = 640
INTERMEDIATE = 1536
LAYERS = 12
HEADS = 10
KV_HEADS = 2
MAX_LEN = 256


def build_tokenizer():
    tok = Tokenizer.from_file(TOK_JSON)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        model_max_length=MAX_LEN,
    )
    return fast


class ChatDataset(Dataset):
    def __init__(self, path, tokenizer):
        self.examples = []
        bos = tokenizer.bos_token_id
        eos = tokenizer.eos_token_id
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                prompt = f"Human: {r['instruction'].strip()}\nAssistant: "
                response = r["response"].strip()
                # Build ids manually to avoid the tokenizer's post-processor
                # injecting </s> into the prompt, which would misalign labels.
                p_ids = tokenizer.encode(prompt, add_special_tokens=False)
                r_ids = tokenizer.encode(response, add_special_tokens=False)
                ids = [bos] + p_ids + r_ids + [eos]
                labels = [-100] * (1 + len(p_ids)) + r_ids + [eos]
                ids = ids[:MAX_LEN]
                labels = labels[:MAX_LEN]
                if len(ids) >= 8:
                    self.examples.append((ids, labels))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


def collate(batch, pad_id):
    maxlen = max(len(x[0]) for x in batch)
    input_ids, labels, attn = [], [], []
    for ids, lab in batch:
        padn = maxlen - len(ids)
        input_ids.append(ids + [pad_id] * padn)
        labels.append(lab + [-100] * padn)
        attn.append([1] * len(ids) + [0] * padn)
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(attn, dtype=torch.long),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-steps", type=int, default=-1)
    args = ap.parse_args()

    tok = build_tokenizer()
    dataset = ChatDataset(DATA, tok)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate(b, tok.pad_token_id),
    )
    print(f"Dataset: {len(dataset)} examples, vocab={tok.vocab_size}", flush=True)

    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        max_position_embeddings=MAX_LEN,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    model = LlamaForCausalLM(config)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,} ({n_params/1e6:.2f}M)", flush=True)

    model.train()
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(loader) * args.epochs
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(total_steps * 0.03))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    os.makedirs(MODEL_DIR, exist_ok=True)
    step = 0
    t0 = time.time()
    done = False
    for epoch in range(args.epochs):
        for batch in loader:
            input_ids, labels, attn = batch
            outputs = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            loss = outputs.loss
            (loss / args.grad_accum).backward()
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                sched.step()
                optim.zero_grad(set_to_none=True)

            if (step + 1) % 10 == 0:
                elapsed = time.time() - t0
                sps = (step + 1) / elapsed
                eta = (total_steps - step - 1) / sps if sps > 0 else 0
                print(
                    f"step {step+1}/{total_steps} loss {loss.item():.4f} "
                    f"lr {sched.get_last_lr()[0]:.2e} {sps:.2f}step/s eta {eta/60:.1f}min",
                    flush=True,
                )

            step += 1
            if step >= total_steps:
                done = True
                break
        if done:
            break

    model.eval()
    model.save_pretrained(MODEL_DIR, safe_serialization=True)
    tok.save_pretrained(MODEL_DIR)
    print(f"Saved model -> {MODEL_DIR}", flush=True)
    print(f"Total time: {(time.time()-t0)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
