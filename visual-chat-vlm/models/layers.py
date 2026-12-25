import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.model import ModelConfig


# ============================================================
# RMS NORMALIZATION
# ============================================================

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype

        x = x.float()

        variance = x.square().mean(
            dim=-1,
            keepdim=True,
        )

        x = x * torch.rsqrt(variance + self.eps)

        return (self.weight.float() * x).to(dtype)


# ============================================================
# ROTARY POSITIONAL EMBEDDINGS
# ============================================================

class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim,
        max_seq_len=4096,
        theta=10000.0,
    ):
        super().__init__()

        assert head_dim % 2 == 0

        self.head_dim = head_dim
        self.max_seq_len = max_seq_len

        inv_freq = 1.0 / (
            theta ** (
                torch.arange(
                    0,
                    head_dim,
                    2,
                    dtype=torch.float32,
                ) / head_dim
            )
        )

        positions = torch.arange(
            max_seq_len,
            dtype=torch.float32,
        )

        frequencies = torch.outer(
            positions,
            inv_freq,
        )

        self.register_buffer(
            "cos_cache",
            frequencies.cos(),
            persistent=False,
        )

        self.register_buffer(
            "sin_cache",
            frequencies.sin(),
            persistent=False,
        )

    def forward(self, x, start_pos=0):
        seq_len = x.size(-2)
        end_pos = start_pos + seq_len

        if end_pos > self.max_seq_len:
            raise ValueError(
                f"Sequence ends at {end_pos}, "
                f"maximum is {self.max_seq_len}"
            )

        cos = self.cos_cache[start_pos:end_pos]
        sin = self.sin_cache[start_pos:end_pos]

        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]

        dtype = x.dtype

        x_even = x[..., 0::2].float()
        x_odd = x[..., 1::2].float()

        rotated_even = x_even * cos - x_odd * sin
        rotated_odd = x_even * sin + x_odd * cos

        rotated = torch.stack(
            (rotated_even, rotated_odd),
            dim=-1,
        )

        return rotated.flatten(-2).to(dtype)


# ============================================================
# GROUPED QUERY ATTENTION
# ============================================================

class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.dim = config.dim
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim

        self.num_groups = (
            self.num_heads // self.num_kv_heads
        )

        self.dropout = config.dropout

        self.q_proj = nn.Linear(
            config.dim,
            self.num_heads * self.head_dim,
            bias=False,
        )

        self.k_proj = nn.Linear(
            config.dim,
            self.num_kv_heads * self.head_dim,
            bias=False,
        )

        self.v_proj = nn.Linear(
            config.dim,
            self.num_kv_heads * self.head_dim,
            bias=False,
        )

        self.out_proj = nn.Linear(
            self.num_heads * self.head_dim,
            config.dim,
            bias=False,
        )

    def repeat_kv(self, x):
        if self.num_groups == 1:
            return x

        return x.repeat_interleave(
            self.num_groups,
            dim=1,
        )

    def forward(
        self,
        x,
        rope,
        attention_mask=None,
        past_kv=None,
        use_cache=False,
    ):
        batch_size, seq_len, _ = x.shape

        # Query projection
        q = self.q_proj(x)

        q = q.view(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

        # Key projection
        k = self.k_proj(x)

        k = k.view(
            batch_size,
            seq_len,
            self.num_kv_heads,
            self.head_dim,
        ).transpose(1, 2)

        # Value projection
        v = self.v_proj(x)

        v = v.view(
            batch_size,
            seq_len,
            self.num_kv_heads,
            self.head_dim,
        ).transpose(1, 2)

        past_length = (
            0 if past_kv is None
            else past_kv[0].size(-2)
        )

        # Rotary positional embeddings
        q = rope(q, start_pos=past_length)
        k = rope(k, start_pos=past_length)

        # Append cached keys and values
        if past_kv is not None:
            past_k, past_v = past_kv

            k = torch.cat(
                (past_k, k),
                dim=-2,
            )

            v = torch.cat(
                (past_v, v),
                dim=-2,
            )

        # Store compact KV heads
        present_kv = (k, v) if use_cache else None

        # Expand for PyTorch 2.0 SDPA compatibility
        k = self.repeat_kv(k)
        v = self.repeat_kv(v)

        total_length = k.size(-2)

        is_causal = (
            past_length == 0
            and attention_mask is None
            and seq_len > 1
        )

        mask = None

        if attention_mask is not None:
            if attention_mask.ndim != 2:
                raise ValueError(
                    "attention_mask must have shape [B, T]"
                )

            if attention_mask.shape != (
                batch_size,
                total_length,
            ):
                raise ValueError(
                    "Mask must cover all cached and current tokens."
                )

            mask = attention_mask.to(
                device=x.device,
                dtype=torch.bool,
            )[:, None, None, :]

        # Explicit causal mask when padding or cached chunks exist
        if seq_len > 1 and not is_causal:
            query_positions = torch.arange(
                past_length,
                past_length + seq_len,
                device=x.device,
            )

            key_positions = torch.arange(
                total_length,
                device=x.device,
            )

            causal_mask = (
                key_positions[None, :]
                <= query_positions[:, None]
            )

            causal_mask = causal_mask[None, None, :, :]

            mask = (
                causal_mask
                if mask is None
                else mask & causal_mask
            )

        attention = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=(
                self.dropout if self.training else 0.0
            ),
            is_causal=is_causal,
        )

        attention = (
            attention
            .transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.dim)
        )

        output = self.out_proj(attention)

        return output, present_kv


# ============================================================
# SWIGLU FEED FORWARD NETWORK
# ============================================================

class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.gate_proj = nn.Linear(
            config.dim,
            config.hidden_dim,
            bias=False,
        )

        self.up_proj = nn.Linear(
            config.dim,
            config.hidden_dim,
            bias=False,
        )

        self.down_proj = nn.Linear(
            config.hidden_dim,
            config.dim,
            bias=False,
        )

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        values = self.up_proj(x)

        x = gate * values
        x = self.down_proj(x)

        return self.dropout(x)


# ============================================================
# TRANSFORMER DECODER BLOCK
# ============================================================

class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.attention_norm = RMSNorm(
            config.dim,
            config.norm_eps,
        )

        self.attention = GroupedQueryAttention(config)

        self.ffn_norm = RMSNorm(
            config.dim,
            config.norm_eps,
        )

        self.feed_forward = SwiGLU(config)

        self.residual_dropout = nn.Dropout(
            config.dropout
        )

    def forward(
        self,
        x,
        rope,
        attention_mask=None,
        past_kv=None,
        use_cache=False,
    ):
        attention_output, present_kv = self.attention(
            self.attention_norm(x),
            rope=rope,
            attention_mask=attention_mask,
            past_kv=past_kv,
            use_cache=use_cache,
        )

        x = x + self.residual_dropout(
            attention_output
        )

        x = x + self.feed_forward(
            self.ffn_norm(x)
        )

        return x, present_kv