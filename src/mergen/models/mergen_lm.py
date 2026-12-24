"""Mergen dil modeli: spike tabanlı (SNN) Transformer ve aynı mimarinin dense kontrolü.

Ortak iskelet: gömme → N blok (pre-LayerNorm, RoPE'li dikkat, SwiGLU FFN) → LayerNorm → çıkış
katmanı (gömmeyle bağlı ağırlık). Dikkat skorları (Q·K, softmax) her düzende float kalır.

Spike düzenleri (`spike_mode`):
- "inputs" (güncel, 2026-12-22): her büyük doğrusal katmanın girişi spike'tır: W_q/W_k/W_v
  (ortak giriş), W_o, W_1/W_2 (ortak giriş), W_3 ve çıkış katmanı. Böylece çarpımların
  tamamı "aktif girişlere karşılık gelen ağırlık satırlarını topla" biçiminde yapılabilir.
- "v_ffn" (M09–M11): yalnız attention V ve FFN ara katmanı ikili spike, FFN'de iki spike'ın
  VE'si. Eski kayıtları yüklemek ve karşılaştırmak için korunur.

`dense_sites` (yalnız "inputs"): spike'a çevrilmeyip float kalan giriş yerleri; ablasyon
için. Yerler: "qk" (W_q/W_k girişi), "v" (W_v girişi), "attn_out" (W_o girişi), "ffn_in"
(W_1/W_2 girişi), "ffn_mid" (W_3 girişi), "head" (çıkış katmanı girişi). Boş = hepsi spike.

Spike seviyesi (`spike_levels` = S): nöron token başına 0..S spike atar (`spike_signed` ise
−S..S). S=1 ve işaretsiz, klasik ikili spike'tır. Değer tamsayı olduğu için çıkarımda
"satırı k kez topla" ya da S sanal zaman adımına açılmış ikili spike olarak çalışır.

Zar potansiyeli token ekseninde taşınır: u_t = membrane_beta·u_{t−1} + x_t (sıfırlama yok;
eğitimde paralel hesaplanabilsin diye doğrusal tutuldu). Seçenekler (ablasyon, HAFIZA 6.10):
- `membrane_reset`: yumuşak sıfırlama, ateşlenen spike'lar zardan düşülür:
  u_t = beta·(u_{t−1} − s_{t−1}·eşik) + x_t. Klasik LIF'e en yakın biçim; sıralı hesaplanır.
- `membrane_learnable`: her nöron katmanı β'sını öğrenir (β = sigmoid(parametre),
  başlangıç membrane_beta).
"""

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

SPIKE_MODES = ("inputs", "v_ffn")
SPIKE_SITES = ("qk", "v", "attn_out", "ffn_in", "ffn_mid", "head")


def build_rope_cache(max_seq: int, head_dim: int, base: float = 10000.0, device: Optional[torch.device] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """RoPE için cos ve sin önbelleği üretir: (1, 1, max_seq, head_dim)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos()[None, None], emb.sin()[None, None]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    """Q ve K'ye RoPE döndürmesi uygular; cos/sin dizinin konumlarına göre kesilmiş olmalı."""
    T = q.size(-2)
    cos_t = cos[:, :, :T, :].to(q.dtype)
    sin_t = sin[:, :, :T, :].to(q.dtype)
    return q * cos_t + _rotate_half(q) * sin_t, k * cos_t + _rotate_half(k) * sin_t


class _Spike(torch.autograd.Function):
    """İkili spike: ileri geçişte basamak (x > 0), geri geçişte atan vekil türevi."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad / (1 + (math.pi * x) ** 2)


def spike(u: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    """İkili spike: u eşiği aşınca 1."""
    return _Spike.apply(u - threshold)


class _MultiSpike(torch.autograd.Function):
    """Çok seviyeli spike: n = clamp(floor(|u| / eşik), 0, S), işaretliyse sign(u)·n.

    Geri geçişte en yakın basamak sınırına (k·eşik) göre atan vekil türevi kullanılır;
    S=1 işaretsizde ikili spike'ın türeviyle birebir aynıdır.
    """

    @staticmethod
    def forward(ctx, u, threshold, levels: int, signed: bool):
        mag = u.abs() if signed else u
        n = torch.clamp(torch.floor(mag / threshold), 0, levels)
        ctx.save_for_backward(u, threshold)
        ctx.levels, ctx.signed = levels, signed
        return (torch.sign(u) * n if signed else n).to(u.dtype)

    @staticmethod
    def backward(ctx, grad):
        u, threshold = ctx.saved_tensors
        mag = u.abs() if ctx.signed else u
        step = torch.clamp(torch.round(mag / threshold), 1, ctx.levels)
        return grad / (1 + (math.pi * (mag - step * threshold)) ** 2), None, None, None


def multi_spike(u: torch.Tensor, threshold: torch.Tensor, levels: int, signed: bool) -> torch.Tensor:
    return _MultiSpike.apply(u, threshold, levels, signed)


def leaky_integrate(x: torch.Tensor, beta, state: Optional[torch.Tensor] = None):
    """Zar potansiyelini token ekseninde taşır: u_t = beta * u_{t-1} + x_t (sıfırlama yok).

    state=None ise tüm dizi paralel hesaplanır (pencere her adımda ikiye katlanır);
    state verilirse önceki konumun zarından devam edilir (üretim adımı).
    Dönen: (u (B, T, H), son konumun zarı (B, 1, H)); beta=0 ise zar tutulmaz.
    beta sayı veya gradyanlı skaler tensör (öğrenilebilir β) olabilir.
    """
    beta_val = float(beta)
    if beta_val == 0.0:
        return x, None
    u = x.float()
    shift = 1
    while shift < u.size(1) and beta_val ** shift > 1e-7:
        # F.pad yerine cat: PyTorch 2.4 CPU'da ConstantPadNd geri yayılımı bf16 altında hatalı sınır hesaplıyor
        u = u + (beta ** shift) * torch.cat([u.new_zeros(u.size(0), shift, u.size(2)), u[:, :-shift]], dim=1)
        shift *= 2
    if state is not None:
        decay = beta ** torch.arange(1, u.size(1) + 1, device=u.device, dtype=u.dtype)
        u = u + decay[None, :, None] * state
    return u, u[:, -1:]


class SpikeNeuron(nn.Module):
    """Sızıntılı biriktiren (LIF benzeri) spike nöron katmanı.

    Çıkış: spike sayısı × eşik (scale_output=True; dense ile aynı ölçek, çıkarımda katman
    başına tek çarpan) veya ham spike (eski düzen). Her çağrıda istatistik tutar:
    neuron_rates (nöron başına ateşleme oranı, düzenleyici için gradyanlı), last_rate
    (sıfırdan farklı çıkış oranı) ve last_count (nöron başına ortalama spike sayısı).
    """

    def __init__(self, levels: int = 1, signed: bool = False, threshold: float = 0.5,
                 membrane_beta: float = 0.0, scale_output: bool = True,
                 membrane_reset: bool = False, membrane_learnable: bool = False):
        super().__init__()
        if levels < 1:
            raise ValueError("spike_levels en az 1 olmalı")
        if membrane_learnable and not 0.0 < membrane_beta < 1.0:
            raise ValueError("öğrenilebilir β için başlangıç membrane_beta 0 ile 1 arasında olmalı")
        self.levels, self.signed = int(levels), bool(signed)
        self.membrane_beta, self.scale_output = membrane_beta, scale_output
        self.membrane_reset = bool(membrane_reset)
        self.beta_logit = (nn.Parameter(torch.logit(torch.tensor(float(membrane_beta))))
                           if membrane_learnable else None)
        self.register_buffer("threshold", torch.tensor(float(threshold)))
        self.neuron_rates: Optional[torch.Tensor] = None
        self.last_rate = torch.tensor(0.0)
        self.last_count = torch.tensor(0.0)

    @property
    def beta(self):
        """Etkin zar sızıntı katsayısı: sabit sayı veya öğrenilen sigmoid(parametre)."""
        return torch.sigmoid(self.beta_logit) if self.beta_logit is not None else self.membrane_beta

    def _fire(self, u: torch.Tensor) -> torch.Tensor:
        if self.levels == 1 and not self.signed:
            return spike(u, self.threshold)
        return multi_spike(u, self.threshold, self.levels, self.signed)

    def _integrate_with_reset(self, x: torch.Tensor, state: Optional[torch.Tensor]):
        """Yumuşak sıfırlamalı zar; dönen (u, s, son zar).

        Sıfırlama gradyandan ayrıldığı için u_t = β·u_{t−1} + (x_t − β·r_{t−1}), r = s·eşik:
        önce r gradyansız ve sıralı bulunur (ucuz), sonra zar paralel yolla gradyanlı hesaplanır.
        Sonuç adım adım sıralı hesapla birebir aynıdır.
        """
        beta, th = self.beta, self.threshold
        with torch.no_grad():
            b = float(beta)
            carry = x.new_zeros(x.size(0), x.size(2), dtype=torch.float32) if state is None else state[:, 0].float()
            xf, resets = x.detach().float(), []
            for t in range(x.size(1)):
                u_t = b * carry + xf[:, t]
                mag = u_t.abs() if self.signed else u_t
                n = torch.clamp(torch.floor(mag / th), 0, self.levels)
                r_t = (torch.sign(u_t) * n if self.signed else n) * th
                carry = u_t - r_t
                resets.append(r_t)
            r = torch.stack(resets, dim=1)
        prev_r = torch.cat([r.new_zeros(r.size(0), 1, r.size(2)), r[:, :-1]], dim=1)
        u, _ = leaky_integrate(x.float() - beta * prev_r, beta, state)
        return u, self._fire(u), u[:, -1:] - r[:, -1:]

    def forward(self, x: torch.Tensor, state: Optional[torch.Tensor] = None):
        if self.membrane_reset and float(self.beta) > 0.0:
            u, s, last = self._integrate_with_reset(x, state)
        else:
            u, last = leaky_integrate(x, self.beta, state)
            s = self._fire(u)
        if self.levels == 1 and not self.signed:
            active = s
        else:
            # "En az bir spike" göstergesi; ölü nöron sigortasının gradyanı buradan akar.
            active = spike(u.abs() if self.signed else u, self.threshold)
        self.neuron_rates = active.float().mean(dim=(0, 1))
        self.last_rate = active.detach().float().mean()
        self.last_count = s.detach().abs().float().mean()
        out = s * self.threshold if self.scale_output else s
        return out.to(x.dtype), last


class Attention(nn.Module):
    """RoPE'li çok başlı dikkat; spike düzenine göre girişleri veya V spike'tır."""

    def __init__(self, dim: int, num_heads: int, spike_args: Optional[dict], spike_mode: str, dense_sites=()):
        super().__init__()
        assert dim % num_heads == 0, f"dim ({dim}) num_heads ({num_heads}) ile bölünmeli"
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.spike_mode = spike_mode if spike_args is not None else None
        self.spike_qk = self.spike_v = False
        self.in_spike = self.out_spike = None
        if self.spike_mode == "inputs":
            self.spike_qk, self.spike_v = "qk" not in dense_sites, "v" not in dense_sites
            if self.spike_qk or self.spike_v:
                self.in_spike = SpikeNeuron(**spike_args)
            if "attn_out" not in dense_sites:
                self.out_spike = SpikeNeuron(**spike_args)
        elif self.spike_mode == "v_ffn":
            self.lif_v = SpikeNeuron(threshold=spike_args["threshold"], membrane_beta=spike_args["membrane_beta"], scale_output=False)

    def forward(self, x, cos, sin, past: Optional[dict] = None, present: Optional[dict] = None):
        B, T, D = x.shape
        mem = (lambda name: None) if past is None else (lambda name: past["mem"].get(name))

        def fire(neuron, name, inp):
            s, last = neuron(inp, mem(name))
            if present is not None:
                present["mem"][name] = last
            return s

        s = fire(self.in_spike, "attn_in", x) if (self.spike_qk or self.spike_v) else x
        qk_in, v_in = (s if self.spike_qk else x), (s if self.spike_v else x)
        q = self.wq(qk_in).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.wk(qk_in).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.wv(v_in)
        if self.spike_mode == "v_ffn":
            v = fire(self.lif_v, "v", v)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2).to(q.dtype)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past is not None:
            assert T == 1, "KV cache ile yalnızca tek token eklenebilir"
            k = torch.cat([past["k"], k], dim=2)
            v = torch.cat([past["v"], v], dim=2)
        if present is not None:
            present["k"], present["v"] = k, v

        out = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        if self.out_spike is not None:
            out = fire(self.out_spike, "attn_out", out)
        return self.wo(out)


class FeedForward(nn.Module):
    """SwiGLU FFN. inputs: spike(x) → W_1, W_2 → silu·çarpım → spike → W_3.
    v_ffn: a = spike(W_1 x), b = spike(W_2 x), W_3(a·b). Dense: W_3(silu(W_1 x)·W_2 x)."""

    def __init__(self, dim: int, hidden: int, spike_args: Optional[dict], spike_mode: str, dense_sites=()):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)
        self.spike_mode = spike_mode if spike_args is not None else None
        self.in_spike = self.mid_spike = None
        if self.spike_mode == "inputs":
            if "ffn_in" not in dense_sites:
                self.in_spike = SpikeNeuron(**spike_args)
            if "ffn_mid" not in dense_sites:
                self.mid_spike = SpikeNeuron(**spike_args)
        elif self.spike_mode == "v_ffn":
            legacy = dict(threshold=spike_args["threshold"], membrane_beta=spike_args["membrane_beta"], scale_output=False)
            self.lif1 = SpikeNeuron(**legacy)
            self.lif2 = SpikeNeuron(**legacy)

    def forward(self, x, past: Optional[dict] = None, present: Optional[dict] = None):
        def fire(neuron, name, inp):
            s, last = neuron(inp, None if past is None else past["mem"].get(name))
            if present is not None:
                present["mem"][name] = last
            return s

        if self.spike_mode == "inputs":
            s = fire(self.in_spike, "ffn_in", x) if self.in_spike is not None else x
            h = F.silu(self.w1(s)) * self.w2(s)
            return self.w3(fire(self.mid_spike, "ffn_mid", h) if self.mid_spike is not None else h)
        if self.spike_mode == "v_ffn":
            return self.w3(fire(self.lif1, "a", self.w1(x)) * fire(self.lif2, "b", self.w2(x)))
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class Block(nn.Module):
    """Pre-LayerNorm ve artık (residual) bağlantılı Transformer bloğu."""

    def __init__(self, dim: int, num_heads: int, ffn_hidden: int, spike_args: Optional[dict], spike_mode: str, dense_sites=()):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, spike_args, spike_mode, dense_sites)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, ffn_hidden, spike_args, spike_mode, dense_sites)

    def forward(self, x, cos, sin, past: Optional[dict] = None, use_cache: bool = False):
        present = {"mem": {}} if use_cache else None
        x = x + self.attn(self.norm1(x), cos, sin, past, present)
        x = x + self.ffn(self.norm2(x), past, present)
        return x, present


class MergenLM(nn.Module):
    """Mergen dil modeli. spiking=False aynı mimarinin dense kontrolüdür (parametre sayısı aynı)."""

    def __init__(
        self,
        vocab_size: int = 16384,
        embed_dim: int = 768,
        num_blocks: int = 10,
        num_heads: int = 12,
        ffn_hidden: int = 3072,
        max_seq: int = 4096,
        threshold: float = 0.5,
        spiking: bool = True,
        membrane_beta: float = 0.0,
        spike_mode: str = "inputs",
        spike_levels: int = 1,
        spike_signed: bool = False,
        dense_sites=(),
        membrane_reset: bool = False,
        membrane_learnable: bool = False,
    ):
        super().__init__()
        if spike_mode not in SPIKE_MODES:
            raise ValueError(f"spike_mode {SPIKE_MODES} içinden olmalı: {spike_mode}")
        unknown = set(dense_sites or ()) - set(SPIKE_SITES)
        if unknown:
            raise ValueError(f"dense_sites {SPIKE_SITES} içinden olmalı: {sorted(unknown)}")
        dense_sites = tuple(s for s in SPIKE_SITES if s in set(dense_sites or ()))
        if dense_sites and spike_mode != "inputs":
            raise ValueError("dense_sites yalnız inputs düzeninde kullanılır")
        if spike_mode == "v_ffn" and (spike_levels != 1 or spike_signed):
            raise ValueError("v_ffn düzeni yalnız ikili spike destekler")
        self.vocab_size, self.embed_dim, self.hidden_size = vocab_size, embed_dim, embed_dim
        self.num_blocks, self.num_heads, self.ffn_hidden, self.max_seq = num_blocks, num_heads, ffn_hidden, max_seq
        self.threshold, self.spiking, self.membrane_beta = threshold, spiking, membrane_beta
        self.spike_mode, self.spike_levels, self.spike_signed = spike_mode, spike_levels, spike_signed
        self.dense_sites = dense_sites
        self.membrane_reset, self.membrane_learnable = bool(membrane_reset), bool(membrane_learnable)
        if (membrane_reset or membrane_learnable) and spike_mode != "inputs":
            raise ValueError("membrane_reset ve membrane_learnable yalnız inputs düzeninde kullanılır")
        self.tie_weights = True

        spike_args = dict(levels=spike_levels, signed=spike_signed, threshold=threshold, membrane_beta=membrane_beta,
                          membrane_reset=self.membrane_reset, membrane_learnable=self.membrane_learnable) if spiking else None
        self.embed = nn.Embedding(vocab_size, embed_dim)
        cos, sin = build_rope_cache(max_seq, embed_dim // num_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, ffn_hidden, spike_args, spike_mode, dense_sites) for _ in range(num_blocks)])
        self.norm = nn.LayerNorm(embed_dim)
        self.head_spike = SpikeNeuron(**spike_args) if spiking and spike_mode == "inputs" and "head" not in dense_sites else None
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        # Bağlı ağırlık çıkış katmanı da olduğu için küçük başlatılmalı (std=1 ile ilk kayıp ~668).
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

        self.neurons: List[SpikeNeuron] = [m for m in self.modules() if isinstance(m, SpikeNeuron)]
        self.last_spk_rate = torch.tensor(0.0)
        self.last_spk_count = torch.tensor(0.0)

    def arch_config(self) -> dict:
        """Modeli yeniden kurmaya yeten mimari bilgisi; checkpoint'e yazılır (bkz. loader)."""
        return dict(
            vocab_size=self.vocab_size, embed_dim=self.embed_dim, hidden_size=self.hidden_size,
            num_blocks=self.num_blocks, num_heads=self.num_heads, ffn_hidden=self.ffn_hidden,
            max_seq=self.max_seq, threshold=self.threshold, spiking=self.spiking,
            membrane_beta=self.membrane_beta, spike_mode=self.spike_mode,
            spike_levels=self.spike_levels, spike_signed=self.spike_signed, tie_weights=self.tie_weights,
            dense_sites=list(self.dense_sites),
            membrane_reset=self.membrane_reset, membrane_learnable=self.membrane_learnable,
        )

    def _head(self, x: torch.Tensor, state: Optional[torch.Tensor] = None):
        x = self.norm(x)
        if self.head_spike is None:
            return x, None
        return self.head_spike(x, state)

    def _collect_stats(self) -> torch.Tensor:
        if not self.neurons:
            self.last_spk_rate = self.last_spk_count = torch.tensor(0.0)
        else:
            self.last_spk_rate = torch.stack([n.last_rate for n in self.neurons]).mean()
            self.last_spk_count = torch.stack([n.last_count for n in self.neurons]).mean()
        return self.last_spk_rate

    def forward(
        self,
        input_ids: torch.Tensor,
        num_steps: Optional[int] = None,
        return_spike_rates: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, list]]:
        """Dönen: (logitler, ortalama ateşleme oranı); return_spike_rates=True ise üçüncü
        çıktı her spike noktası için nöron başına oran listesi. num_steps eski arayüzden kalır."""
        input_ids = input_ids[:, : self.max_seq]
        x = self.embed(input_ids)
        for blk in self.blocks:
            x, _ = blk(x, self.rope_cos, self.rope_sin)
        h, _ = self._head(x)
        logits = self.lm_head(h)
        spk_rate = self._collect_stats()
        if return_spike_rates:
            return logits, spk_rate, [n.neuron_rates for n in self.neurons]
        return logits, spk_rate

    @staticmethod
    def cache_length(cache: Optional[dict]) -> int:
        """KV cache'teki token sayısı (cache yoksa 0)."""
        return 0 if cache is None else cache["blocks"][0]["k"].size(2)

    def generate_step(self, input_ids: torch.Tensor, cache: Optional[dict] = None) -> Tuple[torch.Tensor, dict]:
        """KV cache'li üretim: ilk çağrıda tüm istem, sonrakilerde tek token verilir.

        Dönen: (son konumun logitleri (B, vocab), yeni cache). Toplam uzunluk max_seq'i
        aşamaz; aşılacaksa çağıran cache'i sıfırlamalıdır.
        """
        T = input_ids.size(1)
        offset = self.cache_length(cache)
        if offset + T > self.max_seq:
            raise ValueError(f"Bağlam {offset + T} > max_seq {self.max_seq}")
        cos = self.rope_cos[:, :, offset:offset + T, :]
        sin = self.rope_sin[:, :, offset:offset + T, :]
        x = self.embed(input_ids)
        blocks = []
        for i, blk in enumerate(self.blocks):
            x, present = blk(x, cos, sin, None if cache is None else cache["blocks"][i], use_cache=True)
            blocks.append(present)
        h, head_mem = self._head(x, None if cache is None else cache["head"])
        self._collect_stats()
        return self.lm_head(h[:, -1]), {"blocks": blocks, "head": head_mem}
