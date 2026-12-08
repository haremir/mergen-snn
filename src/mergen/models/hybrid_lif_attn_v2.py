"""Mergen-SNN — Hibrit LIF + Attention Dil Modeli v2 (Stage 9).

Stage 8 -> Stage 9 İyileştirmeleri:
1. RoPE (Rotary Position Embedding): max_seq=512 (ve üzeri) için sin/cos döndürme.
2. SpikingFFN: lif3 kaldırıldı; w3(h) çıkışı sürekli (float) olarak residual akışa eklenir.
3. Weight Tying: lm_head.weight = embed.weight (12.6M parametre tasarrufu -> 10 blok).
"""

from typing import Dict, Optional, Tuple, Union

import snntorch as snn
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_rope_cache(max_seq: int, head_dim: int, base: float = 10000.0, device: Optional[torch.device] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """RoPE için cos ve sin önbelleği üretir: (1, 1, max_seq, head_dim)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (T, head_dim // 2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (T, head_dim)
    cos = emb.cos().unsqueeze(0).unsqueeze(0)
    sin = emb.sin().unsqueeze(0).unsqueeze(0)
    return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Q ve K tensörlerine RoPE (cos, sin) döndürmesi uygular."""
    T = q.size(-2)
    cos_t = cos[:, :, :T, :].to(q.dtype)
    sin_t = sin[:, :, :T, :].to(q.dtype)
    q_rot = (q * cos_t) + (_rotate_half(q) * sin_t)
    k_rot = (k * cos_t) + (_rotate_half(k) * sin_t)
    return q_rot, k_rot


class HybridSelfAttentionV2(nn.Module):
    """RoPE destekli Hibrit Self-Attention (Float Q, K + Spike V)."""

    def __init__(self, dim: int, num_heads: int = 12, beta: float = 0.9, threshold: float = 0.5):
        super().__init__()
        assert dim % num_heads == 0, f"dim ({dim}) must be divisible by num_heads ({num_heads})"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.lif_v = snn.Leaky(beta=beta, threshold=threshold)
        self.wo = nn.Linear(dim, dim, bias=False)

        self.register_buffer("last_spk_rate", torch.tensor(0.0), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        mem_states: Dict[str, torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, D = x.shape
        q = self.wq(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        v, mem_v = self.lif_v(self.wv(x), mem_states["v"])
        v_heads = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v_heads.to(q.dtype), is_causal=True)
        out = self.wo(out.transpose(1, 2).contiguous().view(B, T, D))

        self.last_spk_rate = (v > 0).float().mean().detach()
        return out, {"v": mem_v}

    def init_mems(self, batch: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {"v": self.lif_v.init_leaky()}


class SpikingFFNV2(nn.Module):
    """Spiking SwiGLU FFN: ara katmanlarda LIF spike, çıkışta sürekli float (lif3 kaldırıldı)."""

    def __init__(self, dim: int, hidden: int, beta: float = 0.9, threshold: float = 0.5):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

        self.lif1 = snn.Leaky(beta=beta, threshold=threshold)
        self.lif2 = snn.Leaky(beta=beta, threshold=threshold)

        self.register_buffer("last_spk_rate", torch.tensor(0.0), persistent=False)

    def forward(self, x: torch.Tensor, mems: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        a, m1 = self.lif1(self.w1(x), mems["1"])
        b, m2 = self.lif2(self.w2(x), mems["2"])
        h = a * b
        out = self.w3(h)  # Sürekli float çıkış (residual darboğazı yok)

        spk_a = (a > 0).float().mean()
        spk_b = (b > 0).float().mean()
        self.last_spk_rate = ((spk_a + spk_b) / 2.0).detach()
        return out, {"1": m1, "2": m2}

    def init_mems(self, batch: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {"1": self.lif1.init_leaky(), "2": self.lif2.init_leaky()}


class HybridTransformerBlockV2(nn.Module):
    """Pre-LayerNorm ve Residual bağlantılı Hibrit Transformer Bloğu v2."""

    def __init__(self, dim: int, num_heads: int = 12, ffn_hidden: Optional[int] = None, beta: float = 0.9, threshold: float = 0.5):
        super().__init__()
        ffn_hidden = ffn_hidden or dim * 4
        self.norm1 = nn.LayerNorm(dim)
        self.attn = HybridSelfAttentionV2(dim, num_heads, beta, threshold)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = SpikingFFNV2(dim, ffn_hidden, beta, threshold)

    def forward(
        self,
        x: torch.Tensor,
        mems: Dict[str, Dict[str, torch.Tensor]],
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, Dict[str, torch.Tensor]]]:
        a, new_m1 = self.attn(self.norm1(x), mems["attn"], cos, sin)
        x = x + a
        f, new_m2 = self.ffn(self.norm2(x), mems["ffn"])
        x = x + f
        return x, {"attn": new_m1, "ffn": new_m2}

    def init_mems(self, batch: int, device: torch.device) -> Dict[str, Dict[str, torch.Tensor]]:
        return {"attn": self.attn.init_mems(batch, device), "ffn": self.ffn.init_mems(batch, device)}


class HybridLIFTransformerV2(nn.Module):
    """Hibrit LIF + Attention Dil Modeli v2 (Stage 9: RoPE + Float FFN Out + Weight Tying)."""

    def __init__(
        self,
        vocab_size: int = 16384,
        embed_dim: int = 768,
        num_blocks: int = 10,
        num_heads: int = 12,
        ffn_hidden: int = 3072,
        max_seq: int = 512,
        beta: float = 0.9,
        threshold: float = 0.5,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_size = embed_dim
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.ffn_hidden = ffn_hidden
        self.max_seq = max_seq
        self.beta = beta
        self.threshold = threshold
        self.tie_weights = True
        self.is_spike_transformer = True
        self.is_hybrid_lif_attn = True
        self.is_hybrid_v2 = True

        self.embed = nn.Embedding(vocab_size, embed_dim)
        cos, sin = build_rope_cache(max_seq, embed_dim // num_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.blocks = nn.ModuleList([
            HybridTransformerBlockV2(embed_dim, num_heads, ffn_hidden, beta, threshold)
            for _ in range(num_blocks)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # Weight tying (12.6M parametre tasarrufu)

        self.register_buffer("last_spk_rate", torch.tensor(0.0), persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        num_steps: Optional[int] = None,
        return_spikes: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T = input_ids.shape
        T = min(T, self.max_seq)
        input_ids = input_ids[:, :T]

        x = self.embed(input_ids)
        all_mems = [blk.init_mems(B, input_ids.device) for blk in self.blocks]

        for i, blk in enumerate(self.blocks):
            x, all_mems[i] = blk(x, all_mems[i], self.rope_cos, self.rope_sin)

        x = self.norm(x)
        logits = self.lm_head(x)

        rates = [blk.attn.last_spk_rate for blk in self.blocks] + [blk.ffn.last_spk_rate for blk in self.blocks]
        spk_rate = torch.stack(rates).mean().detach()
        self.last_spk_rate = spk_rate
        return logits, spk_rate
