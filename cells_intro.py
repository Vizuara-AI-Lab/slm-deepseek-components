"""Notebook cells, part 1: introduction, setup, data and tokenizer."""

INTRO = r'''# A Tiny SLM with DeepSeek Components

**Vizuara AI Labs · Build SLM from Scratch**

DeepSeek-V2 and DeepSeek-V3 changed three parts of the standard GPT recipe. This notebook builds all three at toy scale, trains the result on TinyStories next to a plain GPT, and measures what each change buys:

| Component | What it replaces | What it buys |
|---|---|---|
| **Multi-Head Latent Attention (MLA)** | caching full keys and values for every head | a KV cache about 5 times smaller, with full multi-head attention kept |
| **DeepSeekMoE** (shared expert + fine-grained routed experts, balanced without an auxiliary loss) | one dense MLP per layer | more parameters at the same compute per token |
| **Multi-Token Prediction (MTP)** | predicting only the next token | a denser training signal, and a draft head for faster decoding later |

Both models see the same tokens in the same order, with the same optimizer, schedule and number of steps. The DeepSeek model is matched to the GPT on **active** parameters per token (the compute each token pays for), not on total parameters, because matching active parameters is what makes a Mixture of Experts worth having.

Runtime on a free Colab T4: under an hour for both models together. (Our measured run took 25 minutes for the GPT and 43 minutes for the DeepSeek model in bf16, which a T4 only emulates; the notebook now uses fp16 on a T4, which is faster.) The DeepSeek model is the slower of the two, because this simple code runs its experts one after another.

> **Before running:** `Runtime → Change runtime type → T4 GPU`. Then `Runtime → Run all`.

Companion notebook (the plain GPT, explained line by line): Lecture 4 in this course.'''

SETUP_MD = r'''## Step 0 · Setup

Two small installs, pinned to versions we tested. `SMOKE = True` shrinks everything (a few thousand stories, 30 steps) so the whole notebook runs on a CPU in a few minutes; we use it to test the code. Leave it `False` for the real run.'''

SETUP = r'''# pinned: tokenizers 1.0 removed the `trainers` module this notebook uses
%pip install -q datasets==5.2.0 tokenizers==0.22.2

import json, math, os, time, random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SMOKE = os.environ.get('SMOKE', '0') == '1'   # True: tiny CPU test of every cell

SEED = 1337
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
# bf16 only on GPUs with native support (compute capability 8.0+: A100, L4, H100).
# torch.cuda.is_bf16_supported() also says True on a T4, where bf16 is only emulated and slow.
if device == 'cuda' and torch.cuda.get_device_capability()[0] >= 8:
    autocast_dtype = torch.bfloat16
elif device == 'cuda':
    autocast_dtype = torch.float16            # T4: fp16 + GradScaler
else:
    autocast_dtype = torch.float32
gpu = torch.cuda.get_device_name(0) if device == 'cuda' else 'none'
print(f'device: {device} ({gpu}) | autocast: {autocast_dtype} | SMOKE: {SMOKE}')'''

DATA_MD = r'''## Step 1 · Data and tokenizer

This is the data pipeline from the plain-GPT notebook, unchanged: stream 150,000 TinyStories, train a 4,096-token byte-level BPE, and join every story into one flat `uint16` array of token ids, separated by an end-of-story token. Both models read random windows from this array.'''

DATA = r'''from datasets import load_dataset
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

N_STORIES = 3_000 if SMOKE else 150_000
VOCAB_SIZE = 4096
EOT = '<|eot|>'

stream = load_dataset('roneneldan/TinyStories', split='train', streaming=True)
stories = []
for ex in stream:
    s = ex['text'].strip()
    if s:
        stories.append(s)
    if len(stories) >= N_STORIES:
        break

tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=[EOT],
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tokenizer.train_from_iterator(stories, trainer)
EOT_ID = tokenizer.token_to_id(EOT)

ids = []
for i in range(0, len(stories), 10_000):
    for enc in tokenizer.encode_batch(stories[i:i + 10_000]):
        ids.extend(enc.ids)
        ids.append(EOT_ID)
data = np.array(ids, dtype=np.uint16)
del ids
n_val = len(data) // 100
train_data, val_data = data[:-n_val], data[-n_val:]
print(f'{len(stories):,} stories | {len(train_data)/1e6:.1f}M train tokens | '
      f'{len(val_data)/1e3:.0f}k val tokens')'''

BATCH = r'''BLOCK_SIZE = 256
BATCH_SIZE = 8 if SMOKE else 32

def get_batch(split, gen):
    """Random (x, y) windows; y is x shifted by one. `gen` makes the order repeatable."""
    arr = train_data if split == 'train' else val_data
    ix = torch.randint(len(arr) - BLOCK_SIZE - 1, (BATCH_SIZE,), generator=gen)
    x = torch.stack([torch.from_numpy(arr[i:i + BLOCK_SIZE].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(arr[i + 1:i + 1 + BLOCK_SIZE].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)'''
