"""Mergen-SNN — SNN Dil Modeli Eğitim Scripti (Stage 2 Char & Stage 3 BPE)."""

import os
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"

import argparse
import math
from pathlib import Path
import sys
import time
from typing import Dict, Optional

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
import yaml

from mergen.data.char_dataset import CharDataset, load_charset
from mergen.data.val_sets import build_val_sets
from mergen.models.snn_lm import CharSNNLM
from mergen.models.snn_lm_bpe import BpeSNNLM
from mergen.training.lm_trainer import (
    eval_epoch_lm,
    get_cosine_schedule_with_warmup,
    train_epoch_lm,
)
from mergen.utils.device import device_name, get_device
from mergen.utils.logger import get_logger

# Windows konsolunda Unicode çıktı uyumluluğu
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

logger = get_logger("mergen.train_lm")


def load_config(config_file: Optional[str] = None) -> dict:
    """default.yaml ve ilgili stage config dosyasını birleştirir."""
    configs_dir = Path("configs")
    default_cfg_path = configs_dir / "default.yaml"

    if config_file:
        stage_cfg_path = Path(config_file)
    else:
        # Öncelik Stage 3 BPE, yoksa Stage 2 Char
        stage3_path = configs_dir / "stage3_bpe.yaml"
        stage2_path = configs_dir / "stage2_char.yaml"
        stage_cfg_path = stage3_path if stage3_path.exists() else stage2_path

    config: Dict = {}
    if default_cfg_path.exists():
        with open(default_cfg_path, "r", encoding="utf-8") as f:
            config.update(yaml.safe_load(f) or {})

    if stage_cfg_path.exists():
        logger.info(f"Yapılandırma yükleniyor: {stage_cfg_path}")
        with open(stage_cfg_path, "r", encoding="utf-8") as f:
            stage_cfg = yaml.safe_load(f) or {}
            for k, v in stage_cfg.items():
                if isinstance(v, dict) and k in config and isinstance(config[k], dict):
                    config[k].update(v)
                else:
                    config[k] = v

    return config


def main():
    parser = argparse.ArgumentParser(description="Mergen-SNN Dil Modeli Eğitimi")
    parser.add_argument("--config", type=str, default=None, help="YAML yapılandırma dosyası yolu")
    parser.add_argument("--max_steps", type=int, default=None, help="Epoch başına maksimum adım (override)")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="Checkpoint'ten devam et ('auto' veya özel dosya yolu)",
    )
    parser.add_argument("--device", type=str, default=None, help="Cihaz tercihi (cuda, auto, cpu, privateuseone)")
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="Checkpoint klasörü (ör. Drive bağlama yolu)")
    args = parser.parse_args()

    cfg = load_config(args.config)

    is_bpe = (
        cfg.get("model", {}).get("name") in ("bpe_snn_lm", "small_snn_lm", "stage5_21m")
        or cfg.get("data", {}).get("name") == "bpe_lm"
        or "bpe" in str(cfg.get("data", {}).get("train_bin", ""))
        or cfg.get("model", {}).get("vocab_size", 0) > 256
    )
    model_name = cfg.get("model", {}).get("name", "")
    cfg_path_str = str(args.config or "")
    if model_name == "hybrid_lif_attn_v2" and not cfg["model"].get("spiking", True):
        prefix = "stage9_dense_100m"
        stage_title = "Aşama 9 kontrol: 107M yoğun (dense) Transformer"
    elif model_name == "hybrid_lif_attn_v2" or "stage9" in cfg_path_str:
        # "9b": hatalı başlatmayla (ilk loss ~668) üretilmiş stage9 checkpoint'lerinden devam edilmesin.
        prefix = "stage9b_hybrid_100m"
        stage_title = "Aşama 9: 107M Hibrit LIF + Attention v2 (RoPE + Float FFN + Weight Tying)"
    elif model_name == "hybrid_lif_attn" or "hybrid" in cfg_path_str or "stage8" in cfg_path_str:
        prefix = "stage8_hybrid_100m"
        stage_title = "Aşama 8: 100M Hibrit LIF + Attention (Float QK, Spike V)"
    elif model_name == "spike_transformer" or "spike_transformer" in cfg_path_str:
        prefix = "stage7_spike_transformer_10m"
        stage_title = "Aşama 7: 10M Spike Transformer (Spikformer/SpikeGPT)"
    elif (
        "stage6" in model_name
        or "50m" in model_name
        or "stage6" in cfg_path_str
        or "50m" in cfg_path_str
        or cfg.get("model", {}).get("embed_dim") in (768, 1400)
    ):
        prefix = "stage6_50m"
        stage_title = "Aşama 6: 50M BPE SNN (Kaggle/GPU)"
    elif "stage5" in model_name or "21m" in model_name or cfg.get("model", {}).get("vocab_size") == 16384:
        prefix = "stage5_21m"
        stage_title = "Aşama 5: 21M BPE SNN (TPU)"
    elif model_name == "small_snn_lm":
        prefix = "small_lm"
        stage_title = "Aşama 4: Small SNN (~9M Parametre)"
    elif is_bpe:
        prefix = "bpe_lm"
        stage_title = "Aşama 3: 10M BPE SNN (Mergen-Pico)"
    else:
        prefix = "lm"
        stage_title = "Aşama 2: Char-SNN"

    run_name = cfg.get("training", {}).get("run_name")
    if run_name:  # deneyler kendi adıyla kaydedilsin, başka koşunun checkpoint'inden devam etmesin
        prefix = run_name
        stage_title = f"{stage_title} | koşu: {run_name}"

    logger.info("==========================================")
    logger.info(f"Mergen-SNN — {stage_title} Eğitimi")
    logger.info("==========================================")

    dev_cfg = cfg.get("device")
    if args.device:
        prefer_device = args.device
    elif isinstance(dev_cfg, dict):
        prefer_device = dev_cfg.get("prefer", "auto")
    elif isinstance(dev_cfg, str):
        prefer_device = dev_cfg
    else:
        prefer_device = cfg.get("training", {}).get("device", "auto")

    device = get_device(prefer=prefer_device)
    dev_name = device_name(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_dir = Path(cfg.get("paths", {}).get("data_processed", "data/processed"))
    checkpoints_dir = Path(args.checkpoint_dir or cfg.get("paths", {}).get("checkpoints", "checkpoints"))
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    block_size = int(cfg.get("data", {}).get("block_size", 128 if is_bpe else 32))
    batch_size = int(cfg.get("data", {}).get("batch_size", 32))
    grad_accum = max(int(cfg.get("training", {}).get("grad_accum_steps", 1)), 1)
    num_workers = int(cfg.get("data", {}).get("num_workers", 0))
    pin_memory = bool(cfg.get("data", {}).get("pin_memory", False))

    embed_dim = int(cfg.get("model", {}).get("embed_dim", 512 if is_bpe else 128))
    hidden_size = int(cfg.get("model", {}).get("hidden_size", 1024 if is_bpe else 256))
    beta = float(cfg.get("model", {}).get("beta", 0.9))
    threshold = float(cfg.get("model", {}).get("threshold", 0.5))
    num_steps = int(cfg.get("model", {}).get("num_steps", block_size))

    epochs = int(cfg.get("training", {}).get("epochs", 3 if is_bpe else 2))
    lr = float(cfg.get("training", {}).get("learning_rate", 0.003 if is_bpe else 0.01))
    momentum = float(cfg.get("training", {}).get("momentum", 0.9))
    foreach = bool(cfg.get("training", {}).get("foreach", False))
    clip_grad_norm = float(cfg.get("training", {}).get("clip_grad_norm", 1.0))
    warmup_steps = int(cfg.get("training", {}).get("warmup_steps", 500))
    chars_per_token = float(cfg.get("training", {}).get("chars_per_token", 3.29 if is_bpe else 1.0))
    optimizer_name = str(cfg.get("training", {}).get("optimizer", "sgd")).lower()
    weight_decay = float(cfg.get("training", {}).get("weight_decay", 0.1))
    precision_cfg = str(cfg.get("training", {}).get("precision", "fp32")).lower()
    eval_every_cfg = cfg.get("training", {}).get("eval_every", None)
    eval_every = int(eval_every_cfg) if eval_every_cfg is not None else None
    val_max_steps = int(cfg.get("training", {}).get("val_max_steps", 100))
    early_stop_patience = int(cfg.get("training", {}).get("early_stop_patience", 0))

    if device.type == "cuda":
        if precision_cfg == "auto":
            precision_cfg = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        elif precision_cfg == "bf16" and not torch.cuda.is_bf16_supported():
            logger.warning("CUDA cihazı bf16 desteklemiyor, fp16 precision'a düşülüyor.")
            precision_cfg = "fp16"
    else:
        precision_cfg = "fp32"

    amp_dtype = (
        torch.bfloat16
        if precision_cfg == "bf16"
        else (torch.float16 if precision_cfg == "fp16" else None)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16 and device.type == "cuda"))
    spike_reg_weight = float(cfg.get("training", {}).get("spike_reg_weight", 0.0))
    target_spike = float(cfg.get("training", {}).get("target_spike", 0.25))
    spike_min_rate = float(cfg.get("training", {}).get("spike_min_rate", 0.0))
    spike_dead_weight = float(cfg.get("training", {}).get("spike_dead_weight", 0.0))

    max_steps_per_epoch = args.max_steps or cfg.get("training", {}).get("max_steps_per_epoch", None)
    if max_steps_per_epoch is not None:
        max_steps_per_epoch = int(max_steps_per_epoch)
    log_every = int(cfg.get("training", {}).get("log_every", 100))
    checkpoint_every = int(cfg.get("training", {}).get("checkpoint_every", 500))
    resume_cfg = cfg.get("training", {}).get("resume", False)
    resume_flag = args.resume if args.resume is not None else resume_cfg

    # Tokenizer ve Vocab Boyutu
    if is_bpe:
        from tokenizers import Tokenizer
        # Tokenizer ve Vocab Boyutu
        import glob
        tok_cfg = cfg.get("data", {}).get("tokenizer_path")
        tok_path = None
        for cand in [
            tok_cfg,
            data_dir / "tokenizer_bpe_v2.json",
            data_dir / "tokenizer_bpe.json",
        ]:
            if cand and Path(cand).exists():
                tok_path = Path(cand)
                break
        if tok_path is None:
            kg_tok = glob.glob("/kaggle/input/**/tokenizer*.json", recursive=True)
            if kg_tok:
                tok_path = Path(kg_tok[0])
                logger.info(f"Tokenizer Kaggle input'tan bulundu: {tok_path}")
            else:
                tok_path = Path(tok_cfg) if tok_cfg else (data_dir / "tokenizer_bpe_v2.json")

        if not tok_path.exists():
            raise FileNotFoundError(
                f"Tokenizer dosyası bulunamadı! Aranan: '{tok_path}'. "
                f"Lütfen dosyanın data/processed/ altında veya Kaggle input olarak eklendiğinden emin olun."
            )

        tokenizer = Tokenizer.from_file(str(tok_path))
        vocab_size = int(cfg.get("model", {}).get("vocab_size", tokenizer.get_vocab_size()))

        # Train bin arama
        train_bin_cfg = cfg.get("data", {}).get("train_bin")
        train_bin = None
        for cand in [
            train_bin_cfg,
            data_dir / "bpe_train_v3b.bin",
            data_dir / "bpe_train_v3.bin",
            data_dir / "bpe_train_v2.bin",
            data_dir / "bpe_train.bin",
        ]:
            if cand and Path(cand).exists():
                train_bin = Path(cand)
                break
        if train_bin is None:
            kg_train = glob.glob("/kaggle/input/**/bpe_train*.bin", recursive=True)
            if kg_train:
                v3_train = [f for f in kg_train if "v3" in f]
                train_bin = Path(v3_train[0] if v3_train else kg_train[0])
                logger.info(f"Eğitim verisi Kaggle input'tan bulundu: {train_bin}")
            else:
                train_bin = Path(train_bin_cfg) if train_bin_cfg else (data_dir / "bpe_train_v3.bin")

        if not train_bin.exists():
            raise FileNotFoundError(
                f"Eğitim veri dosyası bulunamadı! Aranan: '{train_bin}'. "
                f"Lütfen Kaggle notebook sağ panelindeki '+ Add Input' butonuna tıklayarak veri setini ekleyin."
            )

        # Val bin arama
        val_bin_cfg = cfg.get("data", {}).get("val_bin")
        val_bin = None
        for cand in [
            val_bin_cfg,
            data_dir / "bpe_val_v3b.bin",
            data_dir / "bpe_val_v3.bin",
            data_dir / "bpe_val_v2.bin",
            data_dir / "bpe_val.bin",
        ]:
            if cand and Path(cand).exists():
                val_bin = Path(cand)
                break
        if val_bin is None:
            kg_val = glob.glob("/kaggle/input/**/bpe_val*.bin", recursive=True)
            if kg_val:
                v3_val = [f for f in kg_val if "v3" in f]
                val_bin = Path(v3_val[0] if v3_val else kg_val[0])
                logger.info(f"Doğrulama verisi Kaggle input'tan bulundu: {val_bin}")
            else:
                val_bin = Path(val_bin_cfg) if val_bin_cfg else (data_dir / "bpe_val_v3.bin")

        if not val_bin.exists():
            raise FileNotFoundError(
                f"Doğrulama veri dosyası bulunamadı! Aranan: '{val_bin}'. "
                f"Lütfen Kaggle notebook sağ panelindeki '+ Add Input' butonuna tıklayarak veri setini ekleyin."
            )
    else:
        charset_path = data_dir / "charset.json"
        stoi, _ = load_charset(charset_path)
        vocab_size = len(stoi)
        train_bin = data_dir / "train.bin"
        val_bin = data_dir / "val.bin"

    use_streaming = bool(cfg.get("data", {}).get("use_streaming", True))
    logger.info(f"Veri kümeleri yükleniyor (streaming={use_streaming}): {train_bin.name} ve {val_bin.name}")
    train_dataset = CharDataset(train_bin, block_size=block_size, stride=block_size, use_streaming=use_streaming)
    val_dataset = CharDataset(val_bin, block_size=block_size, stride=block_size, use_streaming=use_streaming)

    if sys.platform == "win32":
        num_workers = 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )

    # Alan bazında sabit doğrulama kümeleri: hazır dosyalar (v4) ya da sınıflandırıcıyla (v3)
    val_files = cfg.get("data", {}).get("val_files")
    if val_files:
        val_loader = {}
        for name, path in val_files.items():
            path = Path(path)
            if not path.exists():
                raise FileNotFoundError(f"Doğrulama dosyası yok: {path}")
            val_loader[name] = DataLoader(
                CharDataset(path, block_size=block_size, stride=block_size, use_streaming=use_streaming),
                batch_size=batch_size,
                shuffle=False,
            )
        logger.info(f"Alan bazında doğrulama: {', '.join(val_loader)}")
    elif is_bpe and cfg.get("data", {}).get("domain_val", False):
        val_paths = build_val_sets(val_bin, tokenizer, data_dir, window=block_size)
        val_loader = {
            name: DataLoader(
                CharDataset(path, block_size=block_size, stride=block_size, use_streaming=use_streaming),
                batch_size=batch_size,
                shuffle=False,
            )
            for name, path in val_paths.items()
        }
        logger.info(f"Alan bazında doğrulama: {', '.join(val_loader)}")

    # Model oluştur
    tie_weights = bool(cfg.get("model", {}).get("tie_weights", True if embed_dim == hidden_size else False))
    use_cython_cfg = cfg.get("model", {}).get("use_cython")
    if use_cython_cfg is not None:
        use_cython = bool(use_cython_cfg)
    else:
        use_cython = (getattr(device, "type", "") == "cpu")

    if getattr(device, "type", "") in ("tpu", "privateuseone", "cuda"):
        use_cython = False

    if model_name == "hybrid_lif_attn_v2":
        from mergen.models.hybrid_lif_attn_v2 import HybridLIFTransformerV2
        num_blocks = int(cfg.get("model", {}).get("num_blocks", 10))
        num_heads = int(cfg.get("model", {}).get("num_heads", 12))
        ffn_hidden = int(cfg.get("model", {}).get("ffn_hidden", 3072))
        max_seq = int(cfg.get("model", {}).get("max_seq", block_size))
        model = HybridLIFTransformerV2(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_blocks=num_blocks,
            num_heads=num_heads,
            ffn_hidden=ffn_hidden,
            max_seq=max_seq,
            beta=beta,
            threshold=threshold,
            spiking=bool(cfg.get("model", {}).get("spiking", True)),
            membrane_beta=float(cfg.get("model", {}).get("membrane_beta", 0.0)),
        ).to(device)
    elif model_name == "hybrid_lif_attn":
        from mergen.models.hybrid_lif_attn import HybridLIFTransformerLM
        num_blocks = int(cfg.get("model", {}).get("num_blocks", 8))
        num_heads = int(cfg.get("model", {}).get("num_heads", 8))
        ffn_hidden = int(cfg.get("model", {}).get("ffn_hidden", 1024))
        max_seq = int(cfg.get("model", {}).get("max_seq", block_size))
        model = HybridLIFTransformerLM(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_blocks=num_blocks,
            num_heads=num_heads,
            ffn_hidden=ffn_hidden,
            max_seq=max_seq,
            beta=beta,
            threshold=threshold,
        ).to(device)
    elif model_name == "spike_transformer":
        from mergen.models.spike_transformer import SpikeTransformerLM
        num_blocks = int(cfg.get("model", {}).get("num_blocks", 4))
        num_heads = int(cfg.get("model", {}).get("num_heads", 4))
        ffn_hidden = int(cfg.get("model", {}).get("ffn_hidden", 512))
        max_seq = int(cfg.get("model", {}).get("max_seq", block_size))
        model = SpikeTransformerLM(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_blocks=num_blocks,
            num_heads=num_heads,
            ffn_hidden=ffn_hidden,
            max_seq=max_seq,
            beta=beta,
            threshold=threshold,
        ).to(device)
    elif is_bpe:
        model = BpeSNNLM(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_size=hidden_size,
            beta=beta,
            threshold=threshold,
            tie_weights=tie_weights,
            use_cython=use_cython,
        ).to(device)
    else:
        model = CharSNNLM(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_size=hidden_size,
            beta=beta,
            threshold=threshold,
        ).to(device)

    # Parametre dökümü
    print("\n--- Model Katmanları ve Parametre Sayıları ---")
    total_params = 0
    seen_params = set()
    for name, p in model.named_parameters(remove_duplicate=False):
        count = p.numel()
        if p not in seen_params:
            total_params += count
            seen_params.add(p)
            print(f"  {name:<25}: {count:>12,}  (şekil: {list(p.shape)})")
        else:
            print(f"  {name:<25}: {count:>12,}  (şekil: {list(p.shape)}) [Tied / Paylaşımlı]")
    print(f"Toplam Parametre Sayısı: {total_params:,}\n")

    logger.info(f"Cihaz: {dev_name} ({device}) | Precision: {precision_cfg}")
    logger.info(f"Model: {model.__class__.__name__} | vocab={vocab_size}, embed={embed_dim}, hidden={hidden_size}, beta={beta}, threshold={threshold}")
    logger.info(f"Eğitim: batch_size={batch_size}, num_steps={num_steps}, epochs={epochs}, optimizer={optimizer_name}, lr={lr}, wd={weight_decay}, spike_reg={spike_reg_weight}, target_spike={target_spike}")
    logger.info(f"Adım Sınırı (max_steps_per_epoch): {max_steps_per_epoch} | eval_every={eval_every}")

    # Optimizatör: AdamW, Adam veya SGD
    if optimizer_name == "adamw":
        decay_params = []
        no_decay_params = []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "embed" in pname or "pos" in pname:
                no_decay_params.append(p)
            else:
                decay_params.append(p)
        param_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        try:
            optimizer = torch.optim.AdamW(
                param_groups,
                lr=lr,
                betas=(0.9, 0.95),
                fused=(device.type == "cuda"),
            )
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(
                param_groups,
                lr=lr,
                betas=(0.9, 0.95),
            )
    elif optimizer_name == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr,
        )
    else:
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            foreach=foreach,
        )

    # Öğrenme Oranı Planlayıcısı (Warmup + Cosine Decay)
    steps_per_epoch = max_steps_per_epoch if max_steps_per_epoch is not None else len(train_loader) // grad_accum
    total_training_steps = max(epochs * steps_per_epoch, 1)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
        min_lr_ratio=0.1,
    )
    logger.info(f"LR Planlayıcı: Warmup={warmup_steps} adım, Toplam Adım={total_training_steps}")

    if cfg.get("training", {}).get("compile", False) and device.type == "cuda":
        model.compile()  # yerinde derleme: state_dict anahtarları değişmez
        logger.info("torch.compile etkin (ilk adım derleme yüzünden yavaş olur).")

    # Resume kontrolü
    start_epoch = 0
    start_step_in_epoch = 0
    global_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    best_ckpt_path = checkpoints_dir / f"{prefix}_best.pt"

    if resume_flag:
        resume_target = None
        # 1. Eğer doğrudan bir dosya yolu verilmişse
        if isinstance(resume_flag, str) and resume_flag != "auto" and Path(resume_flag).exists():
            resume_target = Path(resume_flag)
        else:
            # 2. Önce en yüksek step checkpoint'ini ara (checkpoints/{prefix}_step*.pt)
            step_files = sorted(
                checkpoints_dir.glob(f"{prefix}_step*.pt"),
                key=lambda f: int(f.stem.replace(f"{prefix}_step", ""))
                if f.stem.replace(f"{prefix}_step", "").isdigit()
                else 0,
            )
            if step_files:
                resume_target = step_files[-1]
            else:
                # 3. Epoch checkpoint'lerini ara (checkpoints/{prefix}_epoch*.pt)
                epoch_files = sorted(
                    checkpoints_dir.glob(f"{prefix}_epoch*.pt"),
                    key=lambda f: int(f.stem.replace(f"{prefix}_epoch", ""))
                    if f.stem.replace(f"{prefix}_epoch", "").isdigit()
                    else 0,
                )
                if epoch_files:
                    resume_target = epoch_files[-1]
                elif (checkpoints_dir / f"{prefix}_best.pt").exists():
                    resume_target = checkpoints_dir / f"{prefix}_best.pt"

        if resume_target and resume_target.exists():
            logger.info(f"Resume checkpoint yükleniyor: {resume_target}")
            try:
                map_loc = "cpu"
                ckpt_data = torch.load(resume_target, map_location=map_loc, weights_only=False)
                ckpt_embed = ckpt_data.get("embed_dim", embed_dim)
                ckpt_hidden = ckpt_data.get("hidden_size", hidden_size)
                is_mismatch = (ckpt_embed != embed_dim) if model_name in ("spike_transformer", "hybrid_lif_attn") else (ckpt_embed != embed_dim or ckpt_hidden != hidden_size)
                if is_mismatch:
                    logger.warning(
                        f"Checkpoint model boyutları uyuşmuyor ({ckpt_embed}x{ckpt_hidden} vs {embed_dim}x{hidden_size}). Sıfırdan başlanıyor."
                    )
                else:
                    model.load_state_dict(ckpt_data["model_state_dict"], strict=False)
                    ckpt_batch_size = ckpt_data.get("batch_size")
                    batch_changed = ckpt_batch_size is not None and (
                        int(ckpt_batch_size) * int(ckpt_data.get("grad_accum", 1)) != batch_size * grad_accum
                    )
                    if batch_changed:
                        logger.warning(
                            f"Batch boyutu değişti ({ckpt_batch_size} -> {batch_size}); optimizer ve scheduler state atlanıyor."
                        )
                    elif "optimizer_state_dict" in ckpt_data and ckpt_data["optimizer_state_dict"] is not None:
                        optimizer.load_state_dict(ckpt_data["optimizer_state_dict"])

                    best_val_loss = ckpt_data.get("best_val_loss", ckpt_data.get("val_loss", float("inf")))
                    if "rng_state" in ckpt_data and ckpt_data["rng_state"] is not None:
                        rng_s = ckpt_data["rng_state"]
                        torch.set_rng_state(rng_s.cpu() if hasattr(rng_s, "cpu") else rng_s)

                    # Token ve adım/epoch hesaplama
                    tokens_per_step = max(batch_size * block_size * grad_accum, 1)
                    if "tokens_seen" in ckpt_data and ckpt_data["tokens_seen"] is not None:
                        tokens_seen = int(ckpt_data["tokens_seen"])
                        global_step = tokens_seen // tokens_per_step
                        start_epoch = global_step // steps_per_epoch
                        start_step_in_epoch = global_step % steps_per_epoch
                    elif "step" in ckpt_data and ckpt_data["step"] is not None:
                        global_step = int(ckpt_data["step"])
                        tokens_seen = global_step * tokens_per_step
                        start_epoch = global_step // steps_per_epoch
                        start_step_in_epoch = global_step % steps_per_epoch
                    elif "epoch" in ckpt_data and ckpt_data["epoch"] is not None:
                        completed_epoch = int(ckpt_data["epoch"])
                        start_epoch = completed_epoch
                        start_step_in_epoch = 0
                        global_step = completed_epoch * steps_per_epoch
                        tokens_seen = global_step * tokens_per_step

                    # Scheduler durumu
                    if not batch_changed and "scheduler_state_dict" in ckpt_data and ckpt_data["scheduler_state_dict"] is not None:
                        scheduler.load_state_dict(ckpt_data["scheduler_state_dict"])
                    else:
                        import warnings
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            for _ in range(global_step):
                                scheduler.step()

                    logger.info(
                        f"Resume başarılı! Kaldığı yer: Epoch {start_epoch + 1}/{epochs}, "
                        f"Epoch-İçi Adım {start_step_in_epoch}/{steps_per_epoch}, Toplam Adım {global_step}, "
                        f"tokens_seen={tokens_seen/1e6:.2f}M, Önceki best_val_loss={best_val_loss:.4f}"
                    )
            except Exception as e:
                logger.warning(f"Resume checkpoint yüklenemedi: {e}")
        else:
            logger.info("Resume için uygun checkpoint bulunamadı, eğitim sıfırdan başlıyor.")

    train_losses = []
    val_losses = []
    total_training_start = time.time()

    for epoch in range(start_epoch, epochs):
        current_start_step = start_step_in_epoch if epoch == start_epoch else 0
        logger.info(f"--- Epoch {epoch + 1}/{epochs} Başladı (Başlangıç Adımı: {current_start_step}/{steps_per_epoch}) ---")
        t0 = time.time()

        best_tracker = {"best_val_loss": best_val_loss}
        train_loss, train_bpb, train_elapsed, step_avg_sec, early_stopped, steps_done = train_epoch_lm(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            num_steps=num_steps,
            max_steps=max_steps_per_epoch,
            log_every=log_every,
            patience_steps=early_stop_patience,
            clip_grad_norm=clip_grad_norm,
            scheduler=scheduler,
            chars_per_token=chars_per_token,
            checkpoint_every=checkpoint_every,
            checkpoint_dir=checkpoints_dir,
            checkpoint_prefix=prefix,
            epoch_idx=epoch,
            global_step_offset=global_step,
            best_val_loss=best_val_loss,
            start_step_in_epoch=current_start_step,
            is_bpe=is_bpe,
            spike_reg_weight=spike_reg_weight,
            target_spike=target_spike,
            spike_min_rate=spike_min_rate,
            spike_dead_weight=spike_dead_weight,
            amp_dtype=amp_dtype,
            scaler=scaler,
            val_loader=val_loader,
            eval_every=eval_every,
            val_max_steps=val_max_steps,
            tokens_seen_offset=tokens_seen,
            batch_size=batch_size,
            grad_accum=grad_accum,
            best_tracker=best_tracker,
        )
        global_step += steps_done
        tokens_seen += steps_done * batch_size * block_size * grad_accum
        best_val_loss = best_tracker["best_val_loss"]

        val_loss, val_bpb, val_elapsed = eval_epoch_lm(
            model=model,
            loader=val_loader,
            device=device,
            num_steps=num_steps,
            max_steps=val_max_steps,
            chars_per_token=chars_per_token,
            amp_dtype=amp_dtype,
        )

        epoch_duration = time.time() - t0
        train_ppl = math.exp(min(train_loss, 20.0))
        val_ppl = math.exp(min(val_loss, 20.0))

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        is_best = val_loss < best_val_loss
        best_tag = " | BEST" if is_best else ""

        logger.info(
            f"Epoch {epoch + 1}/{epochs} Tamamlandı | "
            f"train_loss={train_loss:.4f} ppl={train_ppl:.2f} bpb={train_bpb:.3f} | "
            f"val_loss={val_loss:.4f} ppl={val_ppl:.2f} bpb={val_bpb:.3f} | "
            f"{epoch_duration:.0f}s (step_ort={step_avg_sec * 1000:.1f}ms){best_tag}"
        )

        # Checkpoint kaydet
        ckpt_path = checkpoints_dir / f"{prefix}_epoch{epoch + 1}.pt"
        cpu_model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        ckpt_payload = {
            "epoch": epoch + 1,
            "step": global_step,
            "tokens_seen": tokens_seen,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "block_size": block_size,
            "model_state_dict": cpu_model_state,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "rng_state": torch.get_rng_state(),
            "vocab_size": vocab_size,
            "embed_dim": embed_dim,
            "hidden_size": hidden_size,
            "beta": beta,
            "threshold": threshold,
            "is_bpe": is_bpe,
            "num_blocks": getattr(model, "num_blocks", None),
            "num_heads": getattr(model, "num_heads", None),
            "spiking": getattr(model, "spiking", True),
            "membrane_beta": getattr(model, "membrane_beta", 0.0),
            "max_seq": getattr(model, "max_seq", None),
            "tie_weights": getattr(model, "tie_weights", False),
        }
        torch.save(ckpt_payload, ckpt_path)
        logger.info(f"Checkpoint kaydedildi: {ckpt_path}")

        # Hafifletilmiş ağırlık checkpoint'i (~190MB)
        epoch_weights_path = checkpoints_dir / f"{prefix}_epoch{epoch + 1}_weights.pt"
        torch.save({
            "epoch": epoch + 1,
            "step": global_step,
            "tokens_seen": tokens_seen,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "block_size": block_size,
            "model_state_dict": cpu_model_state,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "vocab_size": vocab_size,
            "embed_dim": embed_dim,
            "hidden_size": hidden_size,
            "beta": beta,
            "threshold": threshold,
            "is_bpe": is_bpe,
            "num_blocks": getattr(model, "num_blocks", None),
            "num_heads": getattr(model, "num_heads", None),
            "spiking": getattr(model, "spiking", True),
            "membrane_beta": getattr(model, "membrane_beta", 0.0),
            "max_seq": getattr(model, "max_seq", None),
            "tie_weights": getattr(model, "tie_weights", False),
        }, epoch_weights_path)
        logger.info(f"Hafif ağırlık kaydedildi: {epoch_weights_path}")

        if is_best:
            best_val_loss = val_loss
            ckpt_payload["best_val_loss"] = best_val_loss
            torch.save(ckpt_payload, best_ckpt_path)
            logger.info(f"Yeni en iyi model kaydedildi: {best_ckpt_path} (val_loss={val_loss:.4f})")

        if early_stopped:
            logger.warning("Plato tespiti nedeniyle eğitim erken durduruldu.")
            break

    # Final model checkpoint
    final_ckpt_path = checkpoints_dir / f"{prefix}_final.pt"
    cpu_model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(
        {
            "epoch": len(train_losses),
            "step": global_step,
            "tokens_seen": tokens_seen,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "block_size": block_size,
            "model_state_dict": cpu_model_state,
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_losses[-1] if train_losses else None,
            "val_loss": val_losses[-1] if val_losses else None,
            "vocab_size": vocab_size,
            "embed_dim": embed_dim,
            "hidden_size": hidden_size,
            "beta": beta,
            "threshold": threshold,
            "is_bpe": is_bpe,
            "num_blocks": getattr(model, "num_blocks", None),
            "num_heads": getattr(model, "num_heads", None),
            "spiking": getattr(model, "spiking", True),
            "membrane_beta": getattr(model, "membrane_beta", 0.0),
            "max_seq": getattr(model, "max_seq", None),
        },
        final_ckpt_path,
    )
    logger.info(f"Final model kaydedildi: {final_ckpt_path}")

    # Eğitim eğrisi kaydet
    if len(train_losses) > 0:
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(train_losses) + 1), train_losses, label="Train Loss", marker="o")
        plt.plot(range(1, len(val_losses) + 1), val_losses, label="Val Loss", marker="s")
        plt.xlabel("Epoch")
        plt.ylabel("Cross-Entropy Loss")
        plt.title(f"Mergen-SNN {stage_title}: Eğitim Eğrisi")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)
        curve_path = checkpoints_dir / f"{prefix}_training_curve.png"
        plt.savefig(curve_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Eğitim eğrisi kaydedildi: {curve_path}")

    total_time = time.time() - total_training_start
    logger.info(f"Tüm süreç tamamlandı. Toplam süre: {total_time:.1f}s")


if __name__ == "__main__":
    main()
