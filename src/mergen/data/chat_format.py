"""Sohbet formatının tek kaynağı: SFT verisi, üretim ve arayüz bunu kullanır.

<system>{system}<endoftext><user>{user}<endoftext><assistant>{yanıt}<endoftext>

Araç çağırma (K43; tokenizer v2'nin <tool_call> ve <tool_result> işaretleriyle):

    <system>{system}

    # Tools
    {"name": ..., "description": ..., "parameters": {...}}     (her satırda bir araç, OpenAI biçimi)
    <endoftext><user>{istek}<endoftext>
    <assistant><tool_call>{"name": ..., "arguments": {...}}<endoftext>   (paralel çağrılar alt alta)
    <tool_result>{"name": ..., "result": {...}}<endoftext>
    <assistant>{son cevap}<endoftext>

OpenAI uyumlu sunucu <tool_call> satırlarını `tool_calls` alanına çevirir; LangChain bind_tools ile bağlanır.
"""

import json
from typing import List, Optional, Sequence, Tuple

# SFT verisiyle aynı olmalı. K49: taban model genel konuşur, alan uzmanlığı LoRA ile gelir (K45).
SYSTEM_PROMPT = "Sen Mergen'sin, yardımsever bir asistansın."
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


TOOL_CALL = "<tool_call>"
TOOL_RESULT = "<tool_result>"


def _dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


Segment = Tuple[str, bool]  # (metin, kaybı hesaplanır mı); eğitilen segment "<assistant>" ile başlar


def tool_dialogue_segments(system: str, tools: Sequence[dict], messages: Sequence[dict]) -> List[Segment]:
    """Araç tanımları ve mesajlar (OpenAI biçimi) → segmentler; yalnız asistan segmentleri eğitilir."""
    head = system.strip()
    if tools:
        head += "\n\n# Tools\n" + "\n".join(_dump(t) for t in tools)
    out = [(f"<system>{head}{END_TOKEN}", False)]
    for m in messages:
        if m["role"] == "user":
            out.append((f"<user>{m['content'].strip()}{END_TOKEN}", False))
        elif m["role"] == "assistant" and m.get("tool_calls"):
            calls = "\n".join(TOOL_CALL + _dump({"name": c["name"], "arguments": c.get("arguments") or {}}) for c in m["tool_calls"])
            out.append((f"<assistant>{calls}{END_TOKEN}", True))
        elif m["role"] == "tool":
            content = m["content"]
            try:
                content = json.loads(content)
            except (TypeError, ValueError):
                pass
            out.append((f"{TOOL_RESULT}{_dump({'name': m.get('name', ''), 'result': content})}{END_TOKEN}", False))
        else:
            out.append((f"<assistant>{m['content'].strip()}{END_TOKEN}", True))
    return out


def render_tool_dialogue(system: str, tools: Sequence[dict], messages: Sequence[dict]) -> str:
    """Araç tanımları ve mesajlar (OpenAI biçimi) → modelin gördüğü düz metin."""
    return "".join(text for text, _ in tool_dialogue_segments(system, tools, messages))


def chat_segments(user: str, assistant: str, system: str = SYSTEM_PROMPT, history: History = ()) -> List[Segment]:
    """build_prompt ile aynı metin, segmentlere bölünmüş; önceki turların asistan yanıtları da eğitilir."""
    out = [(f"<system>{system.strip()}{END_TOKEN}", False)]
    for u, a in [*history, (user, assistant)]:
        out.append((f"<user>{u.strip()}{END_TOKEN}", False))
        out.append((f"<assistant>{a.strip()}{END_TOKEN}", True))
    return out


def parse_tool_calls(text: str) -> List[dict]:
    """Modelin <assistant> çıktısındaki <tool_call> satırları → [{"name", "arguments"}] (sunucu için)."""
    calls = []
    for part in text.split(TOOL_CALL)[1:]:
        part = part.split(END_TOKEN)[0].strip()
        try:
            obj = json.loads(part.splitlines()[0] if part else "")
        except (ValueError, IndexError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            calls.append({"name": obj["name"], "arguments": obj.get("arguments") or {}})
    return calls
