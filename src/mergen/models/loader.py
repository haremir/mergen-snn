"""Hibrit model (v1 / v2 / dense kontrol) checkpoint'ini mimarisini çıkararak yükler."""

from pathlib import Path
from typing import Tuple

import torch

from mergen.models.hybrid_lif_attn import HybridLIFTransformerLM
from mergen.models.hybrid_lif_attn_v2 import HybridLIFTransformerV2


def load_hybrid(path: Path, device="cpu") -> Tuple[torch.nn.Module, dict]:
    """Dönen: (eval modunda model, checkpoint sözlüğü)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"]
    vocab, dim = state["embed.weight"].shape
    blocks = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("blocks."))
    common = dict(
        vocab_size=vocab,
        embed_dim=dim,
        num_blocks=blocks,
        num_heads=ckpt.get("num_heads") or 12,
        ffn_hidden=state["blocks.0.ffn.w1.weight"].shape[0],
        beta=ckpt.get("beta", 0.9),
        threshold=ckpt.get("threshold", 0.5),
    )
    positions = [k for k in state if k.startswith("pos")]
    if positions:  # v1: öğrenilen mutlak konum
        model = HybridLIFTransformerLM(max_seq=state[positions[0]].shape[-2], **common)
    else:  # v2: RoPE
        model = HybridLIFTransformerV2(
            max_seq=ckpt.get("max_seq") or ckpt.get("block_size") or 512,
            spiking=ckpt.get("spiking", True),
            membrane_beta=ckpt.get("membrane_beta", 0.0),
            **common,
        )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), ckpt
