#!/usr/bin/env python3
"""Train a small BPE tokenizer for lmxdgAI1-Flash."""
import json
import os
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors
from tokenizers.normalizers import NFKC, Sequence as NormSequence

WORK = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(WORK, "data", "train.jsonl")
TOK_DIR = os.path.join(WORK, "tokenizer")
os.makedirs(TOK_DIR, exist_ok=True)

texts = []
with open(DATA, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        texts.append(r["instruction"])
        texts.append(r["response"])

# add a general English filler corpus so byte coverage is decent
filler = [
    "The quick brown fox jumps over the lazy dog.",
    "I am a small language model trained to help people with English conversation.",
    "Please tell me more about that, it sounds really interesting.",
    "Would you mind explaining the answer in a simpler way?",
    "Thank you for your time and for being so helpful today.",
    "There are many wonderful places to visit around the world.",
    "Learning something new every day is a great way to grow.",
    "The weather today is lovely and the sun is shining brightly.",
]
texts.extend(filler * 20)

SPECIAL = ["<s>", "</s>", "<pad>", "<unk>"]

tok = Tokenizer(models.BPE(unk_token="<unk>"))
tok.normalizer = NormSequence([NFKC()])
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=4096,
    min_frequency=2,
    special_tokens=SPECIAL,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=False,
)
tok.train_from_iterator(texts, trainer=trainer)

# post processor: <s> ... </s>
tok.post_processor = processors.TemplateProcessing(
    single="<s> $A </s>",
    special_tokens=[
        ("<s>", tok.token_to_id("<s>")),
        ("</s>", tok.token_to_id("</s>")),
    ],
)

out = os.path.join(TOK_DIR, "tokenizer.json")
tok.save(out)
print(f"Tokenizer saved -> {out}, vocab size = {tok.get_vocab_size()}")
print("special ids:", {t: tok.token_to_id(t) for t in SPECIAL})
# quick roundtrip
enc = tok.encode("Hello, how are you today?")
print("roundtrip ids:", enc.ids[:20])
print("roundtrip decode:", tok.decode(enc.ids))
