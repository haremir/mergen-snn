"""Mergen-SNN — SNN Dil Modeli Eğitim, Değerlendirme ve Planlayıcı Fonksiyonları (Stage 2 & 3)."""

import math
from collections import deque
from pathlib import Path
import time
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mergen.utils.logger import get_logger

logger = get_logger("mergen.lm_trainer")


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup ve ardından Cosine Decay uygulayan klasik LLM öğrenme oranı çizelgeleyicisi."""

    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(min_lr_ratio, cosine_decay * (1.0 - min_lr_ratio) + min_lr_ratio)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _build_model_metadata(model: torch.nn.Module, is_bpe: bool) -> dict:
    underlying = getattr(model, "_orig_mod", getattr(model, "module", model))
    return {
        "vocab_size": getattr(underlying, "vocab_size", None),
        "embed_dim": getattr(underlying, "embed_dim", None),
        "hidden_size": getattr(underlying, "hidden_size", None),
        "tie_weights": getattr(underlying, "tie_weights", False),
        "beta": getattr(underlying, "beta", 0.9),
        "threshold": getattr(underlying, "threshold", 1.0),
        "is_bpe": is_bpe,
        "num_blocks": getattr(underlying, "num_blocks", None),
        "num_heads": getattr(underlying, "num_heads", None),
        "spiking": getattr(underlying, "spiking", True),
        "membrane_beta": getattr(underlying, "membrane_beta", 0.0),
        "max_seq": getattr(underlying, "max_seq", None),
    }


def spike_penalty(neuron_rates, weight: float, target: float, min_rate: float = 0.0, dead_weight: float = 0.0) -> torch.Tensor:
    """Katman oranını hedefe çeker; isteğe bağlı olarak min_rate altındaki nöronları uyandırır.

    neuron_rates: her spike noktası için (nöron,) oran vektörü (gradyanlı).
    """
    layer_rates = torch.stack([r.mean() for r in neuron_rates])
    penalty = weight * ((layer_rates - target) ** 2).mean()
    if dead_weight > 0 and min_rate > 0:
        penalty = penalty + dead_weight * torch.stack([F.relu(min_rate - r).pow(2).mean() for r in neuron_rates]).mean()
    return penalty


def train_epoch_lm(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_steps: int = 32,
    max_steps: Optional[int] = None,
    log_every: int = 500,
    patience_steps: int = 5000,
    clip_grad_norm: Optional[float] = 1.0,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    chars_per_token: float = 3.29,
    checkpoint_every: Optional[int] = None,
    checkpoint_dir: Optional[Path] = None,
    checkpoint_prefix: str = "bpe_lm",
    epoch_idx: int = 0,
    global_step_offset: int = 0,
    best_val_loss: float = float("inf"),
    start_step_in_epoch: int = 0,
    is_bpe: bool = True,
    spike_reg_weight: float = 0.0,
    target_spike: float = 0.25,
    spike_min_rate: float = 0.0,
    spike_dead_weight: float = 0.0,
    amp_dtype: Optional[torch.dtype] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    val_loader: Optional[DataLoader] = None,
    eval_every: Optional[int] = None,
    val_max_steps: int = 100,
    tokens_seen_offset: int = 0,
    batch_size: int = 8,
    grad_accum: int = 1,
    best_tracker: Optional[dict] = None,
) -> Tuple[float, float, float, float, bool, int]:
    """SNN Dil Modeli için 1 epoch eğitim adımı.

    Dönen: (avg_loss, avg_bpb, elapsed_sec, avg_step_sec, early_stopped, steps_completed)
    """
    model.train()
    total_loss = 0.0
    total_tokens = 0
    interval_tokens = 0
    step_count = 0
    t_start = time.time()
    t_last_log = t_start

    grad_accum = max(int(grad_accum), 1)
    total_steps = max_steps or len(loader) // grad_accum
    micro_count = 0
    micro_loss = 0.0
    micro_tokens = 0
    optimizer.zero_grad(set_to_none=True)
    best_loss_window = float("inf")
    steps_without_improvement = 0
    early_stopped = False

    ln2 = math.log(2)
    recent_losses = deque(maxlen=100)
    last_spk_ratio = None
    last_spk1_ratio = None
    last_spk2_ratio = None
    last_dead1_pct = 0.0
    last_dead2_pct = 0.0

    non_blocking = device.type == "cuda"
    use_autocast = amp_dtype is not None and device.type == "cuda"
    use_scaler = scaler is not None and scaler.is_enabled()

    for i, (x, y) in enumerate(loader):
        if i < start_step_in_epoch * grad_accum:
            continue

        x = x.to(device, non_blocking=non_blocking)
        y = y.to(device, non_blocking=non_blocking)  # x: (batch, num_steps), y: (batch, num_steps)

        underlying = getattr(model, "_orig_mod", getattr(model, "module", model))
        is_spike_transformer = getattr(underlying, "is_spike_transformer", False)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
            neuron_rates = None
            if is_spike_transformer:
                if spike_reg_weight > 0 and getattr(underlying, "is_hybrid_v2", False):
                    logits, spk_rate_t, neuron_rates = model(x, num_steps, return_spike_rates=True)
                    out = (logits, spk_rate_t)
                else:
                    out = model(x, num_steps)
                if isinstance(out, tuple):
                    logits, spk_rate_t = out
                    last_spk_ratio = spk_rate_t.item() if isinstance(spk_rate_t, torch.Tensor) else float(spk_rate_t)
                else:
                    logits = out
                    last_spk_ratio = getattr(underlying, "last_spk_rate", 0.0)
                    if isinstance(last_spk_ratio, torch.Tensor):
                        last_spk_ratio = last_spk_ratio.item()
                spk1, spk2 = None, None
                spk1_p, spk2_p = None, None
            elif hasattr(underlying, "forward") and hasattr(underlying.forward, "__code__") and "return_spikes" in underlying.forward.__code__.co_varnames:
                logits, spk1, spk2 = model(x, num_steps, return_spikes=True)
                last_spk1_ratio = (spk1 > 0).float().mean().item()
                last_spk2_ratio = (spk2 > 0).float().mean().item()
                spk1_p = spk1.mean(dim=(0, 1))
                spk2_p = spk2.mean(dim=(0, 1))
                last_dead1_pct = (spk1_p < 0.05).float().mean().item() * 100.0
                last_dead2_pct = (spk2_p < 0.05).float().mean().item() * 100.0
            else:
                out = model(x, num_steps)
                logits = out[0] if isinstance(out, tuple) else out
                spk1, spk2 = None, None
                spk1_p, spk2_p = None, None

        target = y[:, :logits.size(1)] if y.size(1) > logits.size(1) else y
        ce_loss = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            target.reshape(-1),
        )

        if neuron_rates:
            loss = ce_loss + spike_penalty(neuron_rates, spike_reg_weight, target_spike, spike_min_rate, spike_dead_weight)
        elif spike_reg_weight > 0 and spk1 is not None and spk2 is not None:
            # Per-neuron target penalty (reg1 + reg2)
            reg1 = ((spk1_p.float() - target_spike) ** 2).mean()
            reg2 = ((spk2_p.float() - target_spike) ** 2).mean()
            # Asymmetric dead neuron hinge penalty (uyuyan nöronları < 10% uyandırır)
            dead_penalty1 = F.relu(0.10 - spk1_p.float()).pow(2).mean() * 50.0
            dead_penalty2 = F.relu(0.10 - spk2_p.float()).pow(2).mean() * 50.0
            spike_reg = spike_reg_weight * (reg1 + reg2) + dead_penalty1 + dead_penalty2
            loss = ce_loss + spike_reg
        elif spike_reg_weight > 0 and spk2 is not None:
            reg2 = ((spk2_p.float() - target_spike) ** 2).mean()
            dead_penalty2 = F.relu(0.10 - spk2_p.float()).pow(2).mean() * 50.0
            loss = ce_loss + spike_reg_weight * reg2 + dead_penalty2
        else:
            loss = ce_loss

        # Gradient accumulation: grad_accum mikro batch -> tek optimizer adımı
        if use_scaler:
            scaler.scale(loss / grad_accum).backward()
        else:
            (loss / grad_accum).backward()
        micro_count += 1
        micro_loss += loss.item()
        micro_tokens += target.numel()
        if micro_count < grad_accum:
            continue

        # Gradient Clipping (surrogate gradient patlamalarını önler)
        if use_scaler:
            scaler.unscale_(optimizer)
        if clip_grad_norm is not None and clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm)
        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if scheduler is not None:
            scheduler.step()

        tokens_in_batch = micro_tokens
        batch_loss = micro_loss / micro_count
        micro_count, micro_loss, micro_tokens = 0, 0.0, 0
        total_loss += batch_loss * tokens_in_batch
        total_tokens += tokens_in_batch
        interval_tokens += tokens_in_batch
        tokens_seen = tokens_seen_offset + total_tokens
        step_count += 1
        current_step_in_epoch = start_step_in_epoch + step_count
        global_step = global_step_offset + step_count
        recent_losses.append(batch_loss)

        # Periyodik validasyon kontrolü
        if val_loader is not None and eval_every and (global_step % eval_every == 0):
            val_loss, val_bpb, val_elapsed = eval_epoch_lm(
                model=model,
                loader=val_loader,
                device=device,
                num_steps=num_steps,
                max_steps=val_max_steps,
                chars_per_token=chars_per_token,
                amp_dtype=amp_dtype,
            )
            model.train()
            val_ppl = math.exp(min(val_loss, 20.0))
            is_best = val_loss < best_val_loss
            best_tag = " | BEST" if is_best else ""
            logger.info(
                f"VAL Step {global_step} | val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f} | "
                f"val_bpb={val_bpb:.3f} | {val_elapsed:.1f}s{best_tag}"
            )
            if is_best:
                best_val_loss = val_loss
                if best_tracker is not None:
                    best_tracker["best_val_loss"] = val_loss
                if checkpoint_dir:
                    cpu_model_state = {k: v.detach().cpu() for k, v in underlying.state_dict().items()}
                    best_path = Path(checkpoint_dir) / f"{checkpoint_prefix}_best.pt"
                    best_payload = {
                        "step": global_step,
                        "tokens_seen": tokens_seen,
                        "batch_size": batch_size,
                        "grad_accum": grad_accum,
                        "block_size": num_steps,
                        "epoch": epoch_idx + 1,
                        "model_state_dict": cpu_model_state,
                        "val_loss": val_loss,
                        "best_val_loss": best_val_loss,
                        **_build_model_metadata(model, is_bpe),
                    }
                    torch.save(best_payload, best_path)

        # Step-level Checkpointing (Her checkpoint_every adımda kaydet, son 3'ü tut)
        if checkpoint_every and checkpoint_dir and (global_step % checkpoint_every == 0):
            ckpt_path = Path(checkpoint_dir) / f"{checkpoint_prefix}_step{global_step}.pt"
            cpu_model_state = {k: v.detach().cpu() for k, v in underlying.state_dict().items()}
            avg_recent_loss = (sum(recent_losses) / len(recent_losses)) if recent_losses else (total_loss / max(total_tokens, 1))
            meta = _build_model_metadata(model, is_bpe)
            torch.save(
                {
                    "step": global_step,
                    "tokens_seen": tokens_seen,
                    "batch_size": batch_size,
                    "grad_accum": grad_accum,
                    "block_size": num_steps,
                    "epoch": epoch_idx + 1,
                    "model_state_dict": cpu_model_state,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                    "best_val_loss": best_val_loss,
                    "rng_state": torch.get_rng_state(),
                    "train_loss": avg_recent_loss,
                    **meta,
                },
                ckpt_path,
            )
            # Hızlı yerel senkronizasyon için hafif ağırlık checkpoint'i
            weights_ckpt_path = Path(checkpoint_dir) / f"{checkpoint_prefix}_step{global_step}_weights.pt"
            torch.save(
                {
                    "step": global_step,
                    "tokens_seen": tokens_seen,
                    "batch_size": batch_size,
                    "grad_accum": grad_accum,
                    "block_size": num_steps,
                    "epoch": epoch_idx + 1,
                    "model_state_dict": cpu_model_state,
                    "best_val_loss": best_val_loss,
                    "train_loss": avg_recent_loss,
                    **meta,
                },
                weights_ckpt_path,
            )
            # Sadece son 3 step checkpoint'ini tut, eskileri sil
            step_files = sorted(
                [f for f in Path(checkpoint_dir).glob(f"{checkpoint_prefix}_step[0-9]*.pt") if not f.stem.endswith("_weights")],
                key=lambda f: int(f.stem.replace(f"{checkpoint_prefix}_step", ""))
                if f.stem.replace(f"{checkpoint_prefix}_step", "").isdigit()
                else 0,
            )
            if len(step_files) > 3:
                for old_f in step_files[:-3]:
                    try:
                        w_old = Path(checkpoint_dir) / f"{old_f.stem}_weights.pt"
                        for stale in (old_f, w_old):
                            if stale.exists():
                                # Drive'da silinen dosya çöpte kota tutar; önce boşalt
                                stale.write_bytes(b"")
                                stale.unlink()
                    except OSError:
                        pass

        if log_every and (current_step_in_epoch % log_every == 0 or current_step_in_epoch == total_steps):
            now = time.time()
            elapsed_interval = max(now - t_last_log, 1e-4)
            steps_in_interval = log_every if current_step_in_epoch % log_every == 0 else (current_step_in_epoch % log_every)
            step_duration = elapsed_interval / max(steps_in_interval, 1)
            steps_per_sec = 1.0 / max(step_duration, 1e-4)
            toks_per_sec = interval_tokens / elapsed_interval
            interval_tokens = 0

            curr_loss = total_loss / max(total_tokens, 1)
            window_loss = sum(recent_losses) / len(recent_losses) if recent_losses else curr_loss
            window_ppl = math.exp(min(window_loss, 20.0))
            window_bpb = window_loss / (ln2 * chars_per_token)
            curr_lr = optimizer.param_groups[0]["lr"]

            if last_spk_ratio is not None:
                spk_str = f" | spk={last_spk_ratio:.1%}"
            elif last_spk1_ratio is not None and last_spk2_ratio is not None:
                spk_str = (
                    f" | spk1={last_spk1_ratio:.1%}(d:{last_dead1_pct:.1f}%) "
                    f"spk2={last_spk2_ratio:.1%}(d:{last_dead2_pct:.1f}%)"
                )
            elif last_spk2_ratio is not None:
                spk_str = f" | spk2={last_spk2_ratio:.1%}(d:{last_dead2_pct:.1f}%)"
            else:
                spk_str = ""

            logger.info(
                f"Step {current_step_in_epoch}/{total_steps} (Total {global_step}) | "
                f"loss={window_loss:.4f} (cum:{curr_loss:.4f}) | ppl={window_ppl:.2f} | bpb={window_bpb:.3f} | lr={curr_lr:.6f}{spk_str} | "
                f"{steps_per_sec:.1f}step/s | {toks_per_sec/1000:.1f}k tok/s | seen={tokens_seen/1e6:.1f}M"
            )
            t_last_log = now

            # Spike Governor (Her 500 adımda spike-sağlık kontrolü)
            if last_spk2_ratio is not None and (current_step_in_epoch % 500 == 0):
                if last_spk2_ratio < 0.12 or last_dead2_pct > 25.0:
                    logger.warning(
                        f"⚠️ Ölü nöron uyarısı: spk2={last_spk2_ratio:.1%} (ölü nöron oranı: %{last_dead2_pct:.1f})"
                    )
                elif last_spk2_ratio > 0.45:
                    logger.warning(
                        f"⚠️ Doygunluk: spk2 çok yüksek (spk2={last_spk2_ratio:.1%} > %45)"
                    )

            # Plato kontrolü (patience_steps > 0 ise ve bu süre boyunca iyileşme yoksa erken durdur)
            if patience_steps and patience_steps > 0:
                if curr_loss < best_loss_window - 1e-4:
                    best_loss_window = curr_loss
                    steps_without_improvement = 0
                else:
                    steps_without_improvement += steps_in_interval
                    if steps_without_improvement >= patience_steps:
                        logger.warning(
                            f"UYARI: {steps_without_improvement} adımdır loss düşmüyor (plato tespit edildi: {curr_loss:.4f}). "
                            f"Erken durdurma tetikleniyor."
                        )
                        early_stopped = True
                        break

        if max_steps and current_step_in_epoch >= max_steps:
            break

    elapsed = time.time() - t_start
    avg_step_sec = elapsed / max(step_count, 1)
    cum_loss = total_loss / max(total_tokens, 1)
    final_loss = sum(recent_losses) / len(recent_losses) if recent_losses else cum_loss
    final_bpb = final_loss / (ln2 * chars_per_token)
    return final_loss, final_bpb, elapsed, avg_step_sec, early_stopped, step_count


def eval_epoch_lm(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_steps: int = 32,
    max_steps: Optional[int] = None,
    chars_per_token: float = 3.29,
    amp_dtype: Optional[torch.dtype] = None,
) -> Tuple[float, float, float]:
    """SNN Dil Modeli için 1 epoch değerlendirme adımı.

    loader bir sözlükse ({"tr": ..., "code": ...}) her alan ayrı ölçülüp loglanır
    ve dönen kayıp alanların eşit ağırlıklı ortalamasıdır.

    Dönen: (avg_loss, avg_bpb, elapsed_sec)
    """
    if isinstance(loader, dict):
        results = {
            name: eval_epoch_lm(model, sub_loader, device, num_steps, max_steps, chars_per_token, amp_dtype)
            for name, sub_loader in loader.items()
        }
        logger.info("VAL alanlar | " + " | ".join(f"{n}={r[0]:.4f}" for n, r in results.items()))
        count = len(results)
        return (
            sum(r[0] for r in results.values()) / count,
            sum(r[1] for r in results.values()) / count,
            sum(r[2] for r in results.values()),
        )
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    step_count = 0
    t_start = time.time()
    ln2 = math.log(2)
    non_blocking = device.type == "cuda"
    use_autocast = amp_dtype is not None and device.type == "cuda"

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
                out = model(x, num_steps)
                logits = out[0] if isinstance(out, tuple) else out

            target = y[:, :logits.size(1)] if y.size(1) > logits.size(1) else y
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                target.reshape(-1),
            )

            tokens_in_batch = target.numel()
            total_loss += loss.item() * tokens_in_batch
            total_tokens += tokens_in_batch
            step_count += 1

            if max_steps and step_count >= max_steps:
                break

    elapsed = time.time() - t_start
    avg_loss = total_loss / max(total_tokens, 1)
    avg_bpb = avg_loss / (ln2 * chars_per_token)
    return avg_loss, avg_bpb, elapsed
