"""Mergen-SNN — Hibrit LIF + Attention Dil Modeli v2 (Stage 9).

Stage 8 -> Stage 9 İyileştirmeleri:
1. RoPE (Rotary Position Embedding): max_seq=512 (ve üzeri) için sin/cos döndürme.
2. SpikingFFN: lif3 kaldırıldı; w3(h) çıkışı sürekli (float) olarak residual akışa eklenir.
3. Weight Tying: lm_head.weight = embed.weight (12.6M parametre tasarrufu -> 10 blok).
"""

import math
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


class _Spike(torch.autograd.Function):
    """Heaviside ileri geçiş, atan vekil türevi (snntorch'un varsayılanı, alpha=2)."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad / (1 + (math.pi * x) ** 2)


def spike(u: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    """snn.Leaky'yi sıfır zarla çağırmaya denk; eğitimde yaklaşık 5 kat hızlı (derlemeyle)."""
    return _Spike.apply(u - threshold)


def leaky_integrate(x: torch.Tensor, beta: float, state: Optional[torch.Tensor] = None):
    """Zar potansiyelini token ekseninde taşır: u_t = beta * u_{t-1} + x_t (sıfırlama yok).

    state=None ise tüm dizi paralel hesaplanır (pencere her adımda ikiye katlanır);
    state verilirse tek token'lık üretim adımıdır.
    Dönen: (u (B, T, H), son konumun zarı (B, 1, H)); beta=0 ise zar tutulmaz.
    """
    if beta == 0.0:
        return x, None
    u = x.float()
    if state is not None:
        u = u + beta * state
    else:
        shift = 1
        while shift < u.size(1) and beta ** shift > 1e-7:
            # F.pad yerine cat: PyTorch 2.4 CPU'da ConstantPadNd geri yayılımı bf16 altında hatalı sınır hesaplıyor
            u = u + (beta ** shift) * torch.cat([u.new_zeros(u.size(0), shift, u.size(2)), u[:, :-shift]], dim=1)
            shift *= 2
    return u, u[:, -1:]


class HybridSelfAttentionV2(nn.Module):
    """RoPE destekli Hibrit Self-Attention (Float Q, K + Spike V)."""

    def __init__(self, dim: int, num_heads: int = 12, beta: float = 0.9, threshold: float = 0.5, spiking: bool = True, membrane_beta: float = 0.0):
        super().__init__()
        self.spiking = spiking
        self.membrane_beta = membrane_beta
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
        past: Optional[tuple] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Optional[tuple]]:
        B, T, D = x.shape
        q = self.wq(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        membrane = None
        if self.spiking:
            u, membrane = leaky_integrate(self.wv(x), self.membrane_beta, None if past is None else past[2])
            v, mem_v = spike(u, self.lif_v.threshold), mem_states["v"]
        else:  # yoğun (dense) kontrol modeli
            v, mem_v = self.wv(x), mem_states["v"]
        v_heads = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2).to(q.dtype)

        if past is not None:
            assert T == 1, "KV cache ile yalnızca tek token eklenebilir"
            k = torch.cat([past[0], k], dim=2)
            v_heads = torch.cat([past[1], v_heads], dim=2)
        present = (k, v_heads, membrane) if use_cache else None

        out = F.scaled_dot_product_attention(q, k, v_heads, is_causal=past is None)
        out = self.wo(out.transpose(1, 2).contiguous().view(B, T, D))

        # Nöron başına ateşleme oranı; spike'ın vekil türevi sayesinde düzenleyiciye gradyan taşır.
        self.neuron_rates = [v.float().mean(dim=(0, 1))] if self.spiking else []
        self.last_spk_rate = (v > 0).float().mean().detach()
        return out, {"v": mem_v}, present

    def init_mems(self, batch: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {"v": self.lif_v.init_leaky()}


class SpikingFFNV2(nn.Module):
    """Spiking SwiGLU FFN: ara katmanlarda LIF spike, çıkışta sürekli float (lif3 kaldırıldı)."""

    def __init__(self, dim: int, hidden: int, beta: float = 0.9, threshold: float = 0.5, spiking: bool = True, membrane_beta: float = 0.0):
        super().__init__()
        self.spiking = spiking
        self.membrane_beta = membrane_beta
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

        self.lif1 = snn.Leaky(beta=beta, threshold=threshold)
        self.lif2 = snn.Leaky(beta=beta, threshold=threshold)

        self.register_buffer("last_spk_rate", torch.tensor(0.0), persistent=False)

    def forward(self, x: torch.Tensor, mems: Dict[str, torch.Tensor], past: tuple = (None, None)):
        membranes = (None, None)
        if self.spiking:
            u1, s1 = leaky_integrate(self.w1(x), self.membrane_beta, past[0])
            u2, s2 = leaky_integrate(self.w2(x), self.membrane_beta, past[1])
            a, m1 = spike(u1, self.lif1.threshold), mems["1"]
            b, m2 = spike(u2, self.lif2.threshold), mems["2"]
            membranes = (s1, s2)
        else:  # standart SwiGLU
            a, m1 = F.silu(self.w1(x)), mems["1"]
            b, m2 = self.w2(x), mems["2"]
        h = a * b
        out = self.w3(h)  # Sürekli float çıkış (residual darboğazı yok)

        self.neuron_rates = [a.float().mean(dim=(0, 1)), b.float().mean(dim=(0, 1))] if self.spiking else []
        spk_a = (a > 0).float().mean()
        spk_b = (b > 0).float().mean()
        self.last_spk_rate = ((spk_a + spk_b) / 2.0).detach()
        return out, {"1": m1, "2": m2}, membranes

    def init_mems(self, batch: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {"1": self.lif1.init_leaky(), "2": self.lif2.init_leaky()}


class HybridTransformerBlockV2(nn.Module):
    """Pre-LayerNorm ve Residual bağlantılı Hibrit Transformer Bloğu v2."""

    def __init__(self, dim: int, num_heads: int = 12, ffn_hidden: Optional[int] = None, beta: float = 0.9, threshold: float = 0.5, spiking: bool = True, membrane_beta: float = 0.0):
        super().__init__()
        ffn_hidden = ffn_hidden or dim * 4
        self.norm1 = nn.LayerNorm(dim)
        self.attn = HybridSelfAttentionV2(dim, num_heads, beta, threshold, spiking, membrane_beta)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = SpikingFFNV2(dim, ffn_hidden, beta, threshold, spiking, membrane_beta)

    def forward(
        self,
        x: torch.Tensor,
        mems: Dict[str, Dict[str, torch.Tensor]],
        cos: torch.Tensor,
        sin: torch.Tensor,
        past: Optional[tuple] = None,
        use_cache: bool = False,
    ):
        a, new_m1, present = self.attn(self.norm1(x), mems["attn"], cos, sin, past, use_cache)
        x = x + a
        f, new_m2, membranes = self.ffn(self.norm2(x), mems["ffn"], (None, None) if past is None else past[3:])
        x = x + f
        if present is not None:
            present = present + membranes
        return x, {"attn": new_m1, "ffn": new_m2}, present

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
        spiking: bool = True,
        membrane_beta: float = 0.0,
    ):
        super().__init__()
        self.spiking = spiking
        self.membrane_beta = membrane_beta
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
            HybridTransformerBlockV2(embed_dim, num_heads, ffn_hidden, beta, threshold, spiking, membrane_beta)
            for _ in range(num_blocks)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # Weight tying (12.6M parametre tasarrufu)
        # Bağlı ağırlık çıkış katmanı da olduğu için küçük başlatılmalı
        # (varsayılan std=1 ile ilk loss ~668, beklenen ln(16384)=9.7).
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

        self.register_buffer("last_spk_rate", torch.tensor(0.0), persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        num_steps: Optional[int] = None,
        return_spikes: bool = False,
        return_spike_rates: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """return_spike_rates=True ise üçüncü çıktı: her spike noktası için nöron başına oran listesi."""
        B, T = input_ids.shape
        T = min(T, self.max_seq)
        input_ids = input_ids[:, :T]

        x = self.embed(input_ids)
        all_mems = [blk.init_mems(B, input_ids.device) for blk in self.blocks]

        for i, blk in enumerate(self.blocks):
            x, all_mems[i], _ = blk(x, all_mems[i], self.rope_cos, self.rope_sin)

        x = self.norm(x)
        logits = self.lm_head(x)

        rates = [blk.attn.last_spk_rate for blk in self.blocks] + [blk.ffn.last_spk_rate for blk in self.blocks]
        spk_rate = torch.stack(rates).mean().detach()
        self.last_spk_rate = spk_rate
        if return_spike_rates:
            neuron_rates = [r for blk in self.blocks for r in blk.attn.neuron_rates + blk.ffn.neuron_rates]
            return logits, spk_rate, neuron_rates
        return logits, spk_rate

    def generate_step(self, input_ids: torch.Tensor, cache: Optional[list] = None) -> Tuple[torch.Tensor, list]:
        """KV cache'li üretim: ilk çağrıda tüm istem, sonrakilerde tek token verilir.

        Dönen: (son konumun logitleri (B, vocab), yeni cache).
        Toplam uzunluk max_seq'i aşamaz; aşılacaksa çağıran cache'i sıfırlamalıdır.
        """
        B, T = input_ids.shape
        offset = 0 if cache is None else cache[0][0].size(2)
        if offset + T > self.max_seq:
            raise ValueError(f"Bağlam {offset + T} > max_seq {self.max_seq}")
        cos = self.rope_cos[:, :, offset:offset + T, :]
        sin = self.rope_sin[:, :, offset:offset + T, :]
        x = self.embed(input_ids)
        new_cache = []
        for i, blk in enumerate(self.blocks):
            past = None if cache is None else cache[i]
            x, _, present = blk(x, blk.init_mems(B, input_ids.device), cos, sin, past, True)
            new_cache.append(present)
        return self.lm_head(self.norm(x[:, -1])), new_cache
