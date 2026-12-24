"""Mergen modeli (spike veya dense) checkpoint'ini, mimarisini ağırlıklardan ve kayıt bilgisinden çıkararak yükler."""

from pathlib import Path
from typing import Tuple

import torch

from mergen.models.mergen_lm import MergenLM

# snntorch ile eğitilmiş eski kayıtlarda (M09–M12) nöron başına kalan, artık kullanılmayan tamponlar.
_LEGACY_SNNTORCH_KEYS = ("graded_spikes_factor", "reset_mechanism_val", ".beta")


def load_model(path: Path, device="cpu") -> Tuple[MergenLM, dict]:
    """Dönen: (eval modunda model, checkpoint sözlüğü)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    spiking = ckpt.get("spiking", True)
    state = {
        k: v for k, v in ckpt["model_state_dict"].items()
        # eski dense kayıtlar da kullanılmayan nöron eşiklerini taşır
        if not k.endswith(_LEGACY_SNNTORCH_KEYS) and (spiking or ".lif" not in k)
    }
    vocab, dim = state["embed.weight"].shape
    model = MergenLM(
        vocab_size=vocab,
        embed_dim=dim,
        num_blocks=1 + max(int(k.split(".")[1]) for k in state if k.startswith("blocks.")),
        num_heads=ckpt.get("num_heads") or 12,
        ffn_hidden=state["blocks.0.ffn.w1.weight"].shape[0],
        max_seq=ckpt.get("max_seq") or ckpt.get("block_size") or 512,
        threshold=ckpt.get("threshold", 0.5),
        spiking=spiking,
        membrane_beta=ckpt.get("membrane_beta", 0.0),
        spike_mode=ckpt.get("spike_mode", "v_ffn"),  # bu alan yoksa kayıt eski düzendedir
        spike_levels=ckpt.get("spike_levels", 1),
        spike_signed=ckpt.get("spike_signed", False),
        dense_sites=ckpt.get("dense_sites", ()),
        membrane_reset=ckpt.get("membrane_reset", False),
        membrane_learnable=ckpt.get("membrane_learnable", False),
    )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), ckpt
