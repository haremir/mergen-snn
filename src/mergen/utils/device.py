import torch


def get_device(prefer: str = "auto") -> torch.device:
    """prefer: 'auto' | 'cuda' | 'cpu'. auto: CUDA varsa CUDA, yoksa CPU.

    DirectML (RX 580) Aralık 2026 ölçümünde ~2k tok/s ile kullanışsız bulunduğu için kaldırıldı (HAFIZA.md).
    """
    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def device_name(device) -> str:
    if getattr(device, "type", "") == "cuda":
        try:
            return f"CUDA ({torch.cuda.get_device_name(device)})"
        except Exception:
            return f"CUDA ({device})"
    return str(device)
