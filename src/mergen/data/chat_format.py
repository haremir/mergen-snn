"""Sohbet formatının tek kaynağı: SFT verisi, üretim ve arayüz bunu kullanır.

<system>{system}<endoftext><user>{user}<endoftext><assistant>{yanıt}<endoftext>
"""

from typing import List, Optional, Sequence, Tuple

SYSTEM_PROMPT = "Sen Mergen'sin, yardımsever bir asistansın. Bilgisayar bilimi ve kodlama konularında uzmansın."  # SFT verisiyle aynı olmalı
END_TOKEN = "<endoftext>"


History = Sequence[Tuple[str, str]]


def build_prompt(user: str, system: str = SYSTEM_PROMPT, history: History = ()) -> str:
    """Modelin yanıtı yazmaya başlayacağı noktaya kadar olan istem (önceki turlar dahil)."""
    turns = "".join(
        f"<user>{u.strip()}{END_TOKEN}<assistant>{a.strip()}{END_TOKEN}" for u, a in history
    )
    return f"<system>{system.strip()}{END_TOKEN}{turns}<user>{user.strip()}{END_TOKEN}<assistant>"


def encode_prompt(
    tokenizer,
    user: str,
    system: str = SYSTEM_PROMPT,
    history: History = (),
    max_len: Optional[int] = None,
) -> List[int]:
    """max_len aşılırsa en eski turlar atılır."""
    history = list(history)
    ids = tokenizer.encode(build_prompt(user, system, history)).ids
    while history and max_len is not None and len(ids) > max_len:
        history.pop(0)
        ids = tokenizer.encode(build_prompt(user, system, history)).ids
    return ids


def end_token_id(tokenizer) -> int:
    token_id = tokenizer.token_to_id(END_TOKEN)
    if token_id is None:
        raise ValueError(f"Tokenizer'da {END_TOKEN} yok; tokenizer_bpe_v2.json kullanın.")
    return token_id
