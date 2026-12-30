"""Notebook cells, part 3: the full DeepSeek-style model, MTP and the checks."""

MODEL_MD = r'''## Step 6 · Multi-Token Prediction and the full model

**Multi-Token Prediction** (DeepSeek-V3) adds a small module after the main model. At position *i* it takes the main model's final hidden state together with the embedding of token *i+1*, runs them through one extra transformer block, and predicts token *i+2* with the shared output head. Its loss is added to the main loss with weight 0.3. Each position now trains on two targets instead of one, and the main model's hidden states are pushed to plan a little further ahead.

At inference the MTP module is simply dropped; DeepSeek-V3 also reuses it as a draft model for speculative decoding. Its parameters are counted separately below because they are training-only.'''

MODEL = r'''class DSBlock(nn.Module):
    def __init__(self, cfg, dense):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(cfg.d_model), RMSNorm(cfg.d_model)
        self.attn = MLA(cfg)
        self.ffn = SwiGLU(cfg.d_model, cfg.dense_hidden) if dense else DeepSeekMoE(cfg)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.norm1(x), cos, sin, cache)
        return x + self.ffn(self.norm2(x))

class MTPModule(nn.Module):
    """Predict token i+2 from the main hidden state at i and the embedding of token i+1."""
    def __init__(self, cfg):
        super().__init__()
        self.norm_h, self.norm_e = RMSNorm(cfg.d_model), RMSNorm(cfg.d_model)
        self.proj = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
        self.block = DSBlock(cfg, dense=True)
        self.norm_out = RMSNorm(cfg.d_model)

    def forward(self, h, next_emb, cos, sin):
        x = self.proj(torch.cat([self.norm_h(h), self.norm_e(next_emb)], dim=-1))
        return self.norm_out(self.block(x, cos, sin))

class TinyDeepSeek(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(DSBlock(cfg, dense=(i < cfg.n_dense_layers))
                                    for i in range(cfg.n_layer))
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.mtp = MTPModule(cfg) if cfg.mtp else None
        cos, sin = rope_tables(cfg.rope_dim, cfg.block_size * 4)
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)
        self.apply(init_weights)

    def moe_layers(self):
        return [b.ffn for b in self.blocks if isinstance(b.ffn, DeepSeekMoE)]

    def forward(self, idx, targets=None, caches=None, start=0):
        T = idx.shape[1]
        cos, sin = self.cos[start:start + T], self.sin[start:start + T]
        x = self.tok_emb(idx)
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, None if caches is None else caches[i])
        logits = self.lm_head(self.norm_f(x))
        if targets is None:
            return logits, None, {}
        main = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        stats = {'main_loss': main.detach()}
        if self.mtp is None or not self.training:
            return logits, main, stats
        # position i sees hidden x[i] and token i+1 (= targets[i]); it predicts targets[i+1]
        h = self.mtp(x[:, :-1], self.tok_emb(targets[:, :-1]), cos[:-1], sin[:-1])
        mtp = F.cross_entropy(self.lm_head(h).flatten(0, 1), targets[:, 1:].flatten())
        stats['mtp_loss'] = mtp.detach()
        return logits, main + self.cfg.mtp_weight * mtp, stats

    def after_step(self):
        return [moe.update_bias() for moe in self.moe_layers()]'''

COUNT_MD = r'''### Counting parameters: total versus active

`total` is everything stored. `active` is what one token actually runs through: for an MoE layer, the router, the shared expert and only 2 of the 8 routed experts. MTP parameters are listed apart because they exist only during training.'''

COUNT = r'''def count(module):
    return sum(p.numel() for p in module.parameters())

def param_report(model):
    total = count(model)
    mtp = count(model.mtp) if getattr(model, 'mtp', None) is not None else 0
    inactive = 0
    for moe in (model.moe_layers() if hasattr(model, 'moe_layers') else []):
        per_expert = count(moe.experts[0])
        inactive += (moe.cfg.n_routed - moe.cfg.top_k) * per_expert
    return {'total': total - mtp, 'active': total - mtp - inactive, 'mtp_only': mtp}

torch.manual_seed(SEED)
gpt = TinyGPT(GPTConfig()).to(device)
torch.manual_seed(SEED)
ds = TinyDeepSeek(DSConfig()).to(device)
reports = {'GPT': param_report(gpt), 'DeepSeek': param_report(ds)}
for name, r in reports.items():
    print(f"{name:9s} total {r['total']/1e6:5.2f}M | active per token {r['active']/1e6:5.2f}M"
          f" | MTP (training only) {r['mtp_only']/1e6:4.2f}M")'''

CHECK_MD = r'''### Two checks before training

1. **The latent cache is exact.** Run a sequence through the model at once, then feed it one token at a time while caching only `c_kv` and the RoPE key. The logits must match.
2. **How big is each cache?** Numbers stored per token, summed over the 6 layers, and the memory that would take for a 1,024-token context in fp16.'''

CHECK = r'''ds.eval()
with torch.no_grad():
    probe = torch.randint(VOCAB_SIZE, (1, 24), device=device)
    full, _, _ = ds(probe)
    caches = [{} for _ in ds.blocks]
    steps = [ds(probe[:, t:t + 1], caches=caches, start=t)[0] for t in range(probe.shape[1])]
    stepwise = torch.cat(steps, dim=1)
err = (full - stepwise).abs().max().item()
print(f'max |full - cached| = {err:.2e}')
assert err < 1e-3, 'latent-cache decoding does not match the full forward pass'

c = DSConfig()
per_token = {
    'GPT (full K and V, every head)': GPTConfig().n_layer * 2 * GPTConfig().d_model,
    'DeepSeek MLA (c_kv + RoPE key)': c.n_layer * (c.kv_rank + c.rope_dim),
}
cached = caches[0]['c_kv'].shape[-1] + caches[0]['k_rope'].shape[-1]
assert cached * c.n_layer == per_token['DeepSeek MLA (c_kv + RoPE key)']
base = per_token['GPT (full K and V, every head)']
for name, n in per_token.items():
    mb = n * 1024 * 2 / 1e6
    note = '' if n == base else f' | {base / n:.1f}x smaller than GPT'
    print(f'{name:32s} {n:5d} numbers/token | 1,024 tokens in fp16: {mb:.2f} MB{note}')
_ = ds.train()'''
