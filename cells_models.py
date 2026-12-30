"""Notebook cells, part 2: the plain GPT and the three DeepSeek components."""

GPT_MD = r'''## Step 2 · The baseline: a plain GPT

The same 12M-parameter GPT as the Lecture 4 notebook: learned position embeddings, LayerNorm, standard multi-head attention and a 4x GELU MLP. The one change is that `forward` also takes the targets and returns the loss, so both models plug into one training loop.'''

GPT = r'''@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = VOCAB_SIZE
    block_size: int = BLOCK_SIZE
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 384

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(out.transpose(1, 2).reshape(B, T, C))

class GPTBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(cfg.d_model), nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.mlp = nn.Sequential(nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=False), nn.GELU(),
                                 nn.Linear(4 * cfg.d_model, cfg.d_model, bias=False))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))

class TinyGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.blocks = nn.ModuleList(GPTBlock(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.apply(init_weights)

    def forward(self, idx, targets=None):
        pos = torch.arange(idx.shape[1], device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        if targets is None:
            return logits, None, {}
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss, {'main_loss': loss.detach()}

    def after_step(self):
        """Hook called after each optimizer step. The GPT has nothing to update."""

def init_weights(m):
    if isinstance(m, (nn.Linear, nn.Embedding)):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)'''

PARTS_MD = r'''## Step 3 · Shared parts: RMSNorm, RoPE and SwiGLU

DeepSeek models are Llama-style underneath: RMSNorm instead of LayerNorm, rotary position embeddings (RoPE) instead of a learned position table, and SwiGLU feed-forward layers. We build these three first, because MLA and the experts are made from them.'''

PARTS = r'''class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight).type_as(x)

def rope_tables(dim, max_len, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    angles = torch.outer(torch.arange(max_len).float(), inv_freq)     # (max_len, dim/2)
    return angles.cos(), angles.sin()

def apply_rope(x, cos, sin):
    """Rotate pairs of channels of x (..., T, dim) by position-dependent angles."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2).type_as(x)

class SwiGLU(nn.Module):
    def __init__(self, d_model, hidden):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))'''

MLA_MD = r'''## Step 4 · Multi-Head Latent Attention

During generation a model keeps the keys and values of every past token, the **KV cache**. In standard attention that is `2 x n_head x head_dim` numbers per token per layer, and at long contexts the cache, not the weights, fills the GPU.

MLA compresses each token into one small **latent vector** `c_kv` (128 numbers here) and caches only that. Keys and values for all heads are re-expanded from the latent when needed. Rotary position does not survive this compression, so MLA adds a small **decoupled RoPE key** (32 numbers, shared by all heads) that carries position separately. The cache per token per layer drops from 2 x 384 = 768 numbers to 128 + 32 = 160.

Queries get a low-rank bottleneck too (384 to 192 and back up). That one saves parameters and activation memory in training; it does not change the cache.

The `cache` argument below is used only for generation; in Step 6 we check that decoding with the small latent cache gives the same logits as running the full sequence.'''

MLA = r'''@dataclass(frozen=True)
class DSConfig:
    vocab_size: int = VOCAB_SIZE
    block_size: int = BLOCK_SIZE
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 384
    # Multi-Head Latent Attention
    q_rank: int = 192          # query bottleneck
    kv_rank: int = 128         # the cached latent c_kv
    nope_dim: int = 64         # per-head query/key channels without position
    rope_dim: int = 32         # decoupled RoPE key, shared by all heads
    v_dim: int = 64            # per-head value channels
    # DeepSeekMoE
    n_dense_layers: int = 1    # the first layer stays dense, as in DeepSeek-V2 and V3
    dense_hidden: int = 1024
    n_routed: int = 8
    n_shared: int = 1
    top_k: int = 2
    expert_hidden: int = 352
    bias_speed: float = 1e-3   # step size of the load-balancing bias
    # Multi-Token Prediction
    mtp: bool = True
    mtp_weight: float = 0.3

class MLA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        H = cfg.n_head
        self.wq_down = nn.Linear(cfg.d_model, cfg.q_rank, bias=False)
        self.q_norm = RMSNorm(cfg.q_rank)
        self.wq_up = nn.Linear(cfg.q_rank, H * (cfg.nope_dim + cfg.rope_dim), bias=False)
        self.wkv_down = nn.Linear(cfg.d_model, cfg.kv_rank + cfg.rope_dim, bias=False)
        self.kv_norm = RMSNorm(cfg.kv_rank)
        self.wkv_up = nn.Linear(cfg.kv_rank, H * (cfg.nope_dim + cfg.v_dim), bias=False)
        self.wo = nn.Linear(H * cfg.v_dim, cfg.d_model, bias=False)

    def forward(self, x, cos, sin, cache=None):
        c, (B, T, _), H = self.cfg, x.shape, self.cfg.n_head
        q = self.wq_up(self.q_norm(self.wq_down(x))).view(B, T, H, -1).transpose(1, 2)
        q_nope, q_rope = q.split([c.nope_dim, c.rope_dim], dim=-1)
        c_kv, k_rope = self.wkv_down(x).split([c.kv_rank, c.rope_dim], dim=-1)
        c_kv = self.kv_norm(c_kv)                                   # (B, T, kv_rank)
        k_rope = apply_rope(k_rope, cos, sin)                       # (B, T, rope_dim)
        q_rope = apply_rope(q_rope, cos, sin)
        past = 0
        if cache is not None:                                       # generation only
            if 'c_kv' in cache:
                past = cache['c_kv'].shape[1]
                c_kv = torch.cat([cache['c_kv'], c_kv], dim=1)
                k_rope = torch.cat([cache['k_rope'], k_rope], dim=1)
            cache['c_kv'], cache['k_rope'] = c_kv, k_rope            # all that is stored
        S = c_kv.shape[1]
        kv = self.wkv_up(c_kv).view(B, S, H, -1).transpose(1, 2)    # re-expand every head
        k_nope, v = kv.split([c.nope_dim, c.v_dim], dim=-1)
        k = torch.cat([k_nope, k_rope.unsqueeze(1).expand(B, H, S, c.rope_dim)], dim=-1)
        q = torch.cat([q_nope, q_rope], dim=-1)
        if past and T > 1:
            raise ValueError('cached decoding feeds one token at a time')
        out = F.scaled_dot_product_attention(q, k, v, is_causal=(past == 0))
        return self.wo(out.transpose(1, 2).reshape(B, T, H * c.v_dim))'''

MOE_MD = r'''## Step 5 · DeepSeekMoE, balanced without an auxiliary loss

A Mixture of Experts layer replaces the one big MLP with many small ones and sends each token to only a few. DeepSeekMoE adds two ideas:

- **Fine-grained experts plus a shared expert.** Here 8 small routed experts (each token picks 2) and 1 **shared** expert that every token always uses. The shared expert learns what all tokens need, so the routed experts are free to specialise.
- **Balancing with a bias instead of a loss** (DeepSeek-V3). If the router sends most tokens to a few experts, the others never learn. The usual fix adds a balancing term to the loss, which pulls against the language-modelling objective. DeepSeek-V3 instead keeps one number per expert, a bias, that is added to the router scores **only when choosing** the top 2. After each step, overloaded experts get their bias lowered and idle ones raised. The weights that mix the expert outputs still come from the unbiased scores, so the gradient is untouched.

Each token pays for the shared expert plus 2 routed experts: 3 x 405k = 1.22M parameters of feed-forward compute, close to the GPT's dense 1.18M MLP. The layer holds 9 experts, 3.65M parameters, three times as much capacity.'''

MOE = r'''class DeepSeekMoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.shared = SwiGLU(cfg.d_model, cfg.n_shared * cfg.expert_hidden)
        self.experts = nn.ModuleList(SwiGLU(cfg.d_model, cfg.expert_hidden)
                                     for _ in range(cfg.n_routed))
        self.router = nn.Linear(cfg.d_model, cfg.n_routed, bias=False)
        self.register_buffer('bias', torch.zeros(cfg.n_routed))    # not trained by gradients
        self.register_buffer('load', torch.zeros(cfg.n_routed))    # tokens per expert, this step

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        scores = torch.sigmoid(self.router(flat).float())           # affinity of token to expert
        top = torch.topk(scores + self.bias, self.cfg.top_k, dim=-1).indices   # bias: choice only
        gates = scores.gather(1, top)
        gates = gates / gates.sum(-1, keepdim=True)                 # mixing weights, unbiased
        if self.training:
            self.load += torch.bincount(top.flatten(), minlength=self.cfg.n_routed).float()
        out = torch.zeros(flat.shape, dtype=torch.float32, device=x.device)
        for e, expert in enumerate(self.experts):
            token, slot = (top == e).nonzero(as_tuple=True)
            if token.numel():
                y = expert(flat[token]).float() * gates[token, slot, None]
                out.index_add_(0, token, y)
        return (out.type_as(x) + self.shared(flat)).view_as(x)

    @torch.no_grad()
    def update_bias(self):
        """Raise the bias of under-loaded experts and lower it for over-loaded ones."""
        if self.load.sum() == 0:
            return None
        frac = self.load / self.load.sum()
        self.bias += self.cfg.bias_speed * torch.sign(frac.mean() - frac)
        self.load.zero_()
        return frac'''
