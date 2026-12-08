"""Alan bazında (TR / EN / kod) sabit doğrulama kümeleri.

Kaynak, eğitimde kullanılmayan doğrulama dosyasıdır. Dosyanın tamamına eşit
aralıklarla yayılmış pencereler alana göre ayrılır; seçim deterministiktir.
"""

import re
from pathlib import Path
from typing import Dict, Optional

import numpy as np

BASE_WINDOW = 512
DOMAINS = ("tr", "en", "code")
_CODE = re.compile(r"(\bdef |\bimport |\breturn\b|[{};]\n|\bself\.|#include|\):\n)")
_TR = re.compile(r"[ğışĞİŞ]")


def classify(text: str, scale: int = 1) -> Optional[str]:
    """Metni 'tr', 'en', 'code' olarak sınıflar; emin değilse None."""
    size = max(len(text), 1)
    if len(_TR.findall(text)) / size > 0.02:
        return "tr"
    if len(_CODE.findall(text)) >= 3 * scale:
        return "code"
    if len(_TR.findall(text)) == 0 and text.lower().count(" the ") >= 5 * scale:
        return "en"
    return None


def build_val_sets(
    val_bin: Path,
    tokenizer,
    out_dir: Path,
    window: int = BASE_WINDOW,
    windows_per_domain: Optional[int] = None,
    candidates: int = 8000,
) -> Dict[str, Path]:
    """val_{tr,en,code}_{window}.bin dosyalarını üretir (varsa yeniden üretmez)."""
    scale = max(window // BASE_WINDOW, 1)
    windows_per_domain = windows_per_domain or max(400 // scale, 1)  # alan başına ~200K token
    out_dir = Path(out_dir)
    paths = {d: out_dir / f"val_{d}_{window}.bin" for d in DOMAINS}
    if all(p.exists() for p in paths.values()):
        return paths

    data = np.memmap(val_bin, dtype=np.uint16, mode="r")
    total = len(data) // window
    step = max(total // candidates, 1)
    picked = {d: [] for d in DOMAINS}
    for index in range(0, total, step):
        chunk = np.array(data[index * window:(index + 1) * window])
        domain = classify(tokenizer.decode(chunk.tolist()), scale)
        if domain:
            picked[domain].append(chunk)

    out_dir.mkdir(parents=True, exist_ok=True)
    for domain, chunks in picked.items():
        if not chunks:
            raise ValueError(f"'{domain}' alanında hiç pencere bulunamadı: {val_bin}")
        # Fazlaysa dosyanın tek bir bölgesine yığılmasın diye eşit aralıkla seyrelt.
        if len(chunks) > windows_per_domain:
            keep = np.linspace(0, len(chunks) - 1, windows_per_domain).astype(int)
            chunks = [chunks[i] for i in keep]
        np.concatenate(chunks).tofile(paths[domain])
    return paths
