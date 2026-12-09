"""Mergen-SNN — Hibrit model (v1 / v2 / dense) SFT (Supervised Fine-Tuning) Scripti.

Pretrain checkpoint'i üzerine
data/sft/sft_train.bin ve data/sft/sft_mask.bin ile maskeli Cross-Entropy SFT uygular.
"""

import argparse
import json
from pathlib import Path
import sys
import time

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from mergen.models.loader import load_hybrid
from mergen.utils.device import device_name, get_device
from mergen.utils.logger import get_logger

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

logger = get_logger("mergen.train_sft")


class SFTDataset(Dataset):
    """data/sft/sft_train.bin ve sft_mask.bin için PyTorch Dataset."""

    def __init__(self, train_bin: Path, mask_bin: Path, seq_len: int = 256, max_model_seq: int = 128):
        raw_x = np.fromfile(train_bin, dtype=np.uint16)
        raw_m = np.fromfile(mask_bin, dtype=np.uint8)
        num_samples = len(raw_x) // seq_len
        self.x = raw_x[: num_samples * seq_len].reshape(num_samples, seq_len)[:, :max_model_seq]
        self.m = raw_m[: num_samples * (seq_len - 1)].reshape(num_samples, seq_len - 1)[:, : max_model_seq - 1]

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        seq = self.x[idx].astype(np.int64)
        mask = self.m[idx].astype(np.float32)
        return torch.from_numpy(seq[:-1]), torch.from_numpy(seq[1:]), torch.from_numpy(mask)


def trim_batch(x, y, mask):
    """Sağdaki dolguyu kırpar: batch'in en uzun gerçek dizisi kadar hesaplanır."""
    positions = mask.nonzero()
    length = int(positions[:, 1].max().item()) + 1 if len(positions) else 1
    return x[:, :length], y[:, :length], mask[:, :length]


def masked_loss(model, x, y, mask, device, amp_dtype):
    x, y, mask = trim_batch(x.to(device), y.to(device), mask.to(device))
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
        logits, _ = model(x)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").view_as(mask)
    return (ce * mask).sum(), mask.sum().clamp(min=1.0)


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype) -> float:
    model.eval()
    total, count = 0.0, 0.0
    for x, y, mask in loader:
        s, n = masked_loss(model, x, y, mask, device, amp_dtype)
        total += s.item()
        count += n.item()
    model.train()
    return total / max(count, 1.0)


def save(path, model, ckpt, **extra):
    keys = ("step", "vocab_size", "embed_dim", "hidden_size", "beta", "threshold", "block_size", "num_blocks", "num_heads", "spiking", "membrane_beta", "max_seq")
    payload = {k: ckpt[k] for k in keys if k in ckpt}
    payload.update(model_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, is_bpe=True, **extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def main():
    parser = argparse.ArgumentParser(description="Mergen-SNN SFT Eğitimi")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/stage9b_hybrid_100m_best.pt")
    parser.add_argument("--output", type=str, default=None, help="Varsayılan: <checkpoint>_sft.pt (en iyi doğrulama)")
    parser.add_argument("--sft-dir", type=str, default="data/sft")
    parser.add_argument("--val-dir", type=str, default="data/sft/val_bin", help="Doğrulama .bin/.mask dizini (yoksa atlanır)")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup", type=float, default=0.05, help="Toplam adımın oranı")
    parser.add_argument("--max-steps", type=int, default=0, help="Duman testi için adım sınırı")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = get_device(prefer=args.device)
    logger.info(f"Cihaz: {device_name(device)} ({device})")

    model, ckpt = load_hybrid(Path(args.checkpoint), device)
    logger.info(f"Pretrain checkpoint yüklendi: {args.checkpoint} (step={ckpt.get('step')}, max_seq={model.max_seq})")

    sft_dir = Path(args.sft_dir)
    meta = json.loads((sft_dir / "sft_meta.json").read_text(encoding="utf-8"))
    ds = SFTDataset(sft_dir / "sft_train.bin", sft_dir / "sft_mask.bin", seq_len=meta["max_seq_len"], max_model_seq=model.max_seq)
    if meta["max_seq_len"] > model.max_seq:
        logger.warning(f"Veri {meta['max_seq_len']} token, model {model.max_seq}: uzun yanıtlar kesilecek.")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    val_dir = Path(args.val_dir)
    val_loader = None
    if (val_dir / "sft_train.bin").exists():
        val_meta = json.loads((val_dir / "sft_meta.json").read_text(encoding="utf-8"))
        val_ds = SFTDataset(val_dir / "sft_train.bin", val_dir / "sft_mask.bin", seq_len=val_meta["max_seq_len"], max_model_seq=model.max_seq)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    logger.info(f"SFT veri seti: {len(ds)} örnek, {len(loader)} adım/epoch, doğrulama: {len(val_loader.dataset) if val_loader else 'yok'}")

    total_steps = args.max_steps or len(loader) * args.epochs
    warmup_steps = max(int(total_steps * args.warmup), 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.5 * (1 + np.cos(np.pi * (s - warmup_steps) / max(total_steps - warmup_steps, 1))) * 0.9 + 0.1,
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else None

    out_path = Path(args.output or str(Path(args.checkpoint).with_suffix("")).removesuffix("_best") + "_sft.pt")
    best = float("inf")
    done = 0
    model.train()
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        total_loss, total_tok = 0.0, 0.0
        for x, y, mask in loader:
            optimizer.zero_grad(set_to_none=True)
            loss_sum, denom = masked_loss(model, x, y, mask, device, amp_dtype)
            (loss_sum / denom).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss_sum.item()
            total_tok += denom.item()
            done += 1
            if done % 200 == 0:
                logger.info(f"  adım {done}/{total_steps} | loss={total_loss / total_tok:.4f} | lr={scheduler.get_last_lr()[0]:.2e}")
            if args.max_steps and done >= args.max_steps:
                break
        avg_loss = total_loss / max(total_tok, 1.0)
        val_loss = evaluate(model, val_loader, device, amp_dtype) if val_loader else avg_loss
        logger.info(f"Epoch {ep}/{args.epochs} | sft_loss={avg_loss:.4f} | val_loss={val_loss:.4f} | ppl={np.exp(min(val_loss, 20)):.2f} | {time.time()-t0:.1f}s")
        if val_loss < best:
            best = val_loss
            save(out_path, model, ckpt, sft_epochs=ep, sft_val_loss=val_loss)
            logger.info(f"SFT checkpoint kaydedildi: {out_path}")
        if args.max_steps and done >= args.max_steps:
            break


if __name__ == "__main__":
    main()
