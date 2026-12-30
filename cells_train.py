"""Notebook cells, part 4: training both models, plots, samples and results."""

TRAIN_MD = r'''## Step 7 · One training loop for both models

The recipe from the plain-GPT notebook: AdamW with betas (0.9, 0.95) and weight decay 0.1 on matrices, linear warmup then cosine decay from 6e-4 to 6e-5, gradient clipping at 1.0, and 2 micro-batches per step (16,384 tokens per step).

Two things make the comparison fair. A seeded generator gives both models **exactly the same batches in the same order**, and validation always uses the same held-out windows. We compare the **main next-token loss** only; the DeepSeek model's MTP loss is reported but left out of the comparison.

After every optimizer step the loop calls `model.after_step()`. For the DeepSeek model that is where the MoE biases are nudged toward balanced load.'''

TRAIN = r'''MAX_STEPS    = 30 if SMOKE else 2500
ACCUM        = 2
LR, MIN_LR   = 6e-4, 6e-5
WARMUP_STEPS = 5 if SMOKE else 100
GRAD_CLIP    = 1.0
EVAL_EVERY   = 10 if SMOKE else 250
EVAL_BATCHES = 2 if SMOKE else 40
LOG_EVERY    = 5 if SMOKE else 50
TOKENS_PER_STEP = BATCH_SIZE * BLOCK_SIZE * ACCUM

def lr_for_step(step):
    if step < WARMUP_STEPS:
        return LR * (step + 1) / WARMUP_STEPS
    frac = min(1.0, (step - WARMUP_STEPS) / max(1, MAX_STEPS - WARMUP_STEPS))
    return MIN_LR + 0.5 * (1.0 + math.cos(math.pi * frac)) * (LR - MIN_LR)

def build_optimizer(model):
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{'params': [p for p in params if p.dim() >= 2], 'weight_decay': 0.1},
              {'params': [p for p in params if p.dim() < 2], 'weight_decay': 0.0}]
    return torch.optim.AdamW(groups, lr=LR, betas=(0.9, 0.95), eps=1e-8)

def autocast():
    return torch.autocast(device_type=device, dtype=autocast_dtype, enabled=(device == 'cuda'))

@torch.no_grad()
def val_loss(model):
    model.eval()
    gen = torch.Generator().manual_seed(SEED + 2)        # the same windows every time
    total = 0.0
    for _ in range(EVAL_BATCHES):
        x, y = get_batch('val', gen)
        with autocast():
            total += model(x, y)[2]['main_loss'].item()
    model.train()
    return total / EVAL_BATCHES

def train(model, name):
    opt = build_optimizer(model)
    scaler = torch.amp.GradScaler(device, enabled=(autocast_dtype == torch.float16))
    gen = torch.Generator().manual_seed(SEED + 1)        # identical batches for every model
    hist = {'step': [], 'loss': [], 'mtp': [], 'val_step': [], 'val': [], 'load': []}
    model.train()
    if device == 'cuda':
        torch.cuda.synchronize()
    t0 = time.time()
    for step in range(1, MAX_STEPS + 1):
        for g in opt.param_groups:
            g['lr'] = lr_for_step(step)
        opt.zero_grad(set_to_none=True)
        main, mtp = 0.0, 0.0
        for _ in range(ACCUM):
            x, y = get_batch('train', gen)
            with autocast():
                _, loss, stats = model(x, y)
            scaler.scale(loss / ACCUM).backward()
            main += stats['main_loss'].item() / ACCUM
            mtp += stats.get('mtp_loss', torch.tensor(0.0)).item() / ACCUM
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(opt)
        scaler.update()
        loads = model.after_step()
        if step % LOG_EVERY == 0 or step == 1:
            hist['step'].append(step); hist['loss'].append(main); hist['mtp'].append(mtp)
            if loads:
                hist['load'].append(loads[0].tolist())       # first MoE layer
            tps = step * TOKENS_PER_STEP / (time.time() - t0)
            extra = f' | mtp {mtp:.3f}' if mtp else ''
            print(f'{name} step {step:5d}/{MAX_STEPS} | loss {main:.4f}{extra} | {tps:,.0f} tok/s')
        if step % EVAL_EVERY == 0 or step == MAX_STEPS:
            hist['val_step'].append(step); hist['val'].append(val_loss(model))
            print(f'  -> {name} val loss {hist["val"][-1]:.4f} | ppl {math.exp(hist["val"][-1]):.2f}')
    if device == 'cuda':
        torch.cuda.synchronize()
    hist['minutes'] = (time.time() - t0) / 60
    hist['tok_per_s'] = MAX_STEPS * TOKENS_PER_STEP / (time.time() - t0)
    return hist

print(f'{TOKENS_PER_STEP:,} tokens/step | {MAX_STEPS * TOKENS_PER_STEP / 1e6:.1f}M tokens per model')'''

RUN_GPT = r'''history = {}
history['GPT'] = train(gpt, 'GPT')'''

RUN_DS = r'''history['DeepSeek'] = train(ds, 'DeepSeek')'''

PLOT_MD = r'''## Step 8 · What changed

Left: validation loss of both models on the same held-out windows. Right: the share of tokens each routed expert received in the first MoE layer. Without balancing, a few experts usually take most of the tokens early on; with the bias, the shares should settle near 1/8 = 12.5% each.'''

PLOT = r'''import matplotlib.pyplot as plt

fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.4))
colors = {'GPT': '#64748b', 'DeepSeek': '#7c3aed'}
for name, h in history.items():
    a.plot(h['val_step'], h['val'], 'o-', ms=4, lw=1.6, color=colors[name], label=f'{name} val')
    a.plot(h['step'], h['loss'], lw=0.8, alpha=0.35, color=colors[name])
a.set_xlabel('optimizer step'); a.set_ylabel('next-token loss'); a.grid(alpha=.25)
a.set_title('Validation loss (faint lines: training loss)'); a.legend()
a.set_ylim(top=max(h['val'][0] for h in history.values()) + 0.3)

load = np.array(history['DeepSeek']['load'])
for e in range(load.shape[1]):
    b.plot(history['DeepSeek']['step'][:len(load)], 100 * load[:, e], lw=1.2, label=f'expert {e}')
b.axhline(100 / load.shape[1], ls=':', color='#94a3b8')
b.set_xlabel('optimizer step'); b.set_ylabel('% of routed tokens'); b.grid(alpha=.25)
b.set_title('Expert load, first MoE layer'); b.legend(ncol=4, fontsize=8)
plt.tight_layout(); plt.show()'''

TABLE = r'''results = {'device': gpu, 'steps': MAX_STEPS, 'tokens_per_model': MAX_STEPS * TOKENS_PER_STEP,
           'kv_numbers_per_token': per_token, 'models': {}}
for name, h in history.items():
    r = reports[name]
    results['models'][name] = {
        'total_params': r['total'], 'active_params': r['active'], 'mtp_params': r['mtp_only'],
        'final_val_loss': h['val'][-1], 'final_val_ppl': math.exp(h['val'][-1]),
        'minutes': h['minutes'], 'tok_per_s': h['tok_per_s'],
        'last_load': h['load'][-1] if h['load'] else None}
print(f"{'model':9s} {'total':>7s} {'active':>7s} {'val loss':>9s} {'val ppl':>8s} {'tok/s':>8s} {'min':>6s}")
for name, m in results['models'].items():
    print(f"{name:9s} {m['total_params']/1e6:6.2f}M {m['active_params']/1e6:6.2f}M "
          f"{m['final_val_loss']:9.4f} {m['final_val_ppl']:8.2f} {m['tok_per_s']:8,.0f} {m['minutes']:6.1f}")
os.makedirs('out', exist_ok=True)
with open('out/results.json', 'w') as f:
    json.dump(results, f, indent=1)
print('saved out/results.json')'''

SAMPLE_MD = r'''## Step 9 · Stories from both models

The same prompts and the same sampling settings (temperature 0.8, top-k 50). The DeepSeek model decodes with its small latent KV cache, so each new token runs one position through the network instead of the whole context.'''

SAMPLE = r'''@torch.no_grad()
def generate(model, prompt, max_new=200, temperature=0.8, top_k=50, seed=0):
    model.eval()
    torch.manual_seed(seed)
    idx = torch.tensor([tokenizer.encode(prompt).ids], device=device)
    use_cache = isinstance(model, TinyDeepSeek)
    caches = [{} for _ in model.blocks] if use_cache else None
    logits = model(idx, caches=caches)[0] if use_cache else None
    out = idx
    for _ in range(max_new):
        if out.shape[1] >= BLOCK_SIZE:
            break
        if not use_cache:
            logits = model(out)[0]
        nxt = logits[:, -1, :] / temperature
        v, _ = torch.topk(nxt, top_k)
        nxt[nxt < v[:, [-1]]] = -float('inf')
        token = torch.multinomial(F.softmax(nxt.float(), dim=-1), 1)
        if token.item() == EOT_ID:
            break
        out = torch.cat([out, token], dim=1)
        if use_cache:
            logits = model(token, caches=caches, start=out.shape[1] - 1)[0]
    model.train()
    return tokenizer.decode(out[0].tolist())

for prompt in ['Once upon a time', 'Tom and Lily went to the park', 'The little dog was sad because']:
    for name, model in (('GPT', gpt), ('DeepSeek', ds)):
        print(f'--- {name} ---\n{generate(model, prompt)}\n')'''

END = r'''## What to take away, and what to try

Our run on one T4 GPU (2,500 steps, 41M tokens per model, the same batches for both):

| | GPT | DeepSeek-style |
|---|---|---|
| Parameters stored | 12.30M | 23.97M (+1.97M MTP, training only) |
| Parameters used per token | 12.30M | 11.81M |
| Final validation loss | 1.949 (perplexity 7.02) | 1.793 (perplexity 6.01) |
| KV cache per token, 6 layers | 4,608 numbers | 960 numbers (4.8x smaller) |
| Training time (bf16 run, before the fp16 fix) | 25.5 min | 43.4 min |

- **The DeepSeek-style model reached a 0.156 lower validation loss while running fewer parameters per token.** It got there sooner as well: its loss at step 1,250 (2.00) is about the GPT's loss at step 2,000.
- **This one run does not say which part did it.** Besides MLA, MoE and MTP, the DeepSeek model also uses RoPE, RMSNorm and SwiGLU, which the plain GPT does not. The experiments below separate them.
- **MLA** cut the KV cache by 4.8 times while every head keeps its own keys and values, and decoding from the small cache matches the full forward pass. At 6 layers and 256 tokens that hardly matters; at DeepSeek-V3's 61 layers and 128,000-token contexts it decides how many users fit on a GPU.
- **Bias balancing** brought every expert to between 12.0% and 13.3% of the routed tokens within a few hundred steps, without any extra term in the loss.
- **The cost is speed:** this simple code runs the experts one after another, so the DeepSeek model trained at 59% of the GPT's tokens per second. Real MoE systems use fused kernels and spread experts across GPUs.

Things worth trying:

1. Set `mtp=False` in `DSConfig` and rerun the DeepSeek model alone. How much of the gain was MTP?
2. Set `n_routed=1, n_shared=1, top_k=1, expert_hidden=512` to turn MoE into a dense SwiGLU of similar size. How much was MoE?
3. Set `bias_speed=0.0` and watch the expert-load plot collapse onto a few experts.
4. Lower `kv_rank` to 64 or 32. When does the cache saving start to cost loss?

*Vizuara AI Labs · Build SLM from Scratch*'''
