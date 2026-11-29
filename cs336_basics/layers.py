import torch
from torch import nn, Tensor
from einops import rearrange, einsum
from jaxtyping import Float, Int, Bool


class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None, std=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))
        if std is None:
            std = (2 / (in_features + out_features)) ** 0.5
        nn.init.trunc_normal_(self.weight, 0, std, -3 * std, 3 * std)

    def forward(self, x: Float[Tensor, " ... d_in"]) -> Float[Tensor, " ... d_out"]:
        return einsum(self.weight, x, " d_out d_in , ... d_in -> ... d_out")


class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, a=-3, b=3)

    def forward(self, token_ids: Int[Tensor, "..."]) -> Float[Tensor, " ... d_model"]:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        # return x # LAYER_NORM_ABLATION
        in_dtype = x.dtype
        x = x.to(torch.float32)

        res = x * (x.pow(2).mean(-1, keepdim=True) + self.eps).rsqrt() * self.weight
        return res.to(in_dtype)


def silu(x: Float[Tensor, "..."]) -> Float[Tensor, "..."]:
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device, dtype)
        self.w2 = Linear(d_ff, d_model, device, dtype)
        self.w3 = Linear(d_model, d_ff, device, dtype)  # SWIGLU

    def forward(self, x: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        return self.w2(silu(self.w1(x)) * self.w3(x))
        # return self.w2(silu(self.w1(x))) # SILU (SWIGLU_ABLATION)


class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        thetas = torch.outer(torch.arange(max_seq_len, device=device),
                             theta ** (-torch.arange(d_k / 2, device=device) / (d_k / 2)))
        self.R_cos = nn.Buffer(thetas.cos(), persistent=False)
        self.R_sin = nn.Buffer(thetas.sin(), persistent=False)

    def forward(self, x: Float[Tensor, " ... sequence_length d_k"],
                token_positions: Int[Tensor, " ... sequence_length"]) -> Float[Tensor, " ... sequence_length d_k"]:
        # return x # NOPE (NO_POS_EMB)
        x = x.unflatten(-1, (-1, 2))
        x0 = x[..., 0]
        x1 = x[..., 1]
        y0 = self.R_cos[token_positions] * x0 - self.R_sin[token_positions] * x1
        y1 = self.R_sin[token_positions] * x0 + self.R_cos[token_positions] * x1
        return torch.stack((y0, y1), dim=-1).flatten(-2)


def softmax(x: Float[Tensor, "..."], dim: int) -> Float[Tensor, "..."]:
    x = torch.exp(x - torch.amax(x, dim=dim, keepdim=True))
    return x / torch.sum(x, dim=dim, keepdim=True)


def scaled_dot_product_attention(q: Float[Tensor, " ... queries d_k"], k: Float[Tensor, " ... keys d_k"],
                                 v: Float[Tensor, " ... keys d_v"],
                                 mask: Bool[Tensor, " ... queries keys"] | None = None):
    attention = einsum(q, k, '... queries d_k, ... keys d_k -> ... queries keys') / q.shape[-1] ** 0.5
    if mask is not None:
        attention.masked_fill_(~mask, -torch.inf)
    return einsum(softmax(attention, -1), v, '... queries keys, ... keys d_v -> ... queries d_v')


class CausalMHA(nn.Module):
    def __init__(self, d_model: int, num_heads: int, rope: RoPE | None = None, device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
        super().__init__()
        self.d_model = d_model
        self.h = num_heads
        self.qkv_proj = Linear(d_model, 3 * d_model, device, dtype)
        self.output_proj = Linear(d_model, d_model, device, dtype)
        self.rope = rope
        self.device = device

    def forward(self, x: Float[Tensor, "... sequence_length d_model"],
                token_positions: Int[Tensor, " ... sequence_length"] | None = None):
        qkv = rearrange(self.qkv_proj.forward(x),
                        '... sequence_length (three h d_kv) -> three h ... sequence_length d_kv', three=3, h=self.h)
        sequence_length = qkv.shape[-2]
        if self.rope is not None:
            qkv[:2] = self.rope(qkv[:2], torch.arange(sequence_length) if token_positions is None else token_positions)
        mha = scaled_dot_product_attention(*qkv, mask=torch.tril(
            torch.ones((sequence_length, sequence_length), device=self.device, dtype=torch.bool)))
        return self.output_proj(rearrange(mha, 'h ... sequence_length d_kv -> ... sequence_length (h d_kv)'))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, rope: RoPE | None = None,
                 device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = CausalMHA(d_model, num_heads, rope, device, dtype)
        self.ffn = SwiGLU(d_model, d_ff, device, dtype)

    def forward(self, x: Float[Tensor, "batch sequence_length d_model"]) -> Float[
        Tensor, "batch sequence_length d_model"]:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        # x = self.ln1(x + self.attn(x)) # POST_NORM (PRE_NORM_ABLATION)
        # x = self.ln2(x + self.ffn(x))
        return x


class TransformerLM(nn.Module):
    def __init__(self, vocab_size: int, context_length: int, d_model: int, num_layers: int, num_heads: int, d_ff: int,
                 rope_theta: float, device: torch.device | None = None, dtype: torch.dtype | None = None,
                 weight_tie: bool = False):
        super().__init__()
        self.rope = RoPE(rope_theta, d_model // num_heads, context_length, device)
        self.token_embeddings = Embedding(vocab_size, d_model, device, dtype)
        self.layers = nn.Sequential(
            *(TransformerBlock(d_model, num_heads, d_ff, self.rope, device, dtype) for _ in range(num_layers)))
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device, dtype,
                              std=(1 / d_model) ** 0.5 if weight_tie else None) # WEIGHT_TIE (ABLATION)
        if weight_tie:
            self.token_embeddings.weight = self.lm_head.weight  # WEIGHT_TIE (ABLATION)
        self.device = device
        self.context_length = context_length

    def forward(self, x: Int[Tensor, " batch_size sequence_length"]) -> Float[
        Tensor, " batch_size sequence_length vocab_size"]:
        return self.lm_head(self.ln_final(self.layers(self.token_embeddings(x))))
