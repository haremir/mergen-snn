"""Şemaya bağlı (kısıtlı) araç çağrısı çözümlemesi.

Model `<assistant>`tan sonra `<tool_call>` yazmaya kendisi karar verir; karar verirse JSON'un iskeleti
şemadan kurulur ve yalnız modelin seçmesi gereken yerlerde model çalışır:
- araç adı ve enum değerleri: şemadaki adaylar arasından dizinin olasılığı en yüksek olan seçilir;
- sayı: yalnız rakam (ve işaret, ondalık) tokenlarına izin verilen açgözlü üretim;
- metin: tırnak kapanana kadar serbest açgözlü üretim;
- isteğe bağlı argüman ve ikinci çağrı: "yaz" ve "yazma" devamlarının olasılığı karşılaştırılır.
Çıktı eğitimdeki biçimle aynıdır (`<tool_call>{"name": ..., "arguments": {...}}` satırları), böylece
`parse_tool_calls` ve LangChain sunucusu (K43) değişmeden kullanılır. Adaylar her seferinde metnin
tamamı yeniden kodlanarak puanlanır (BPE tırnağı noktalamayla birleştirdiği için parça parça kodlama
yanlış olurdu); ortak önek KV cache'ten yeniden kullanılır.
"""

import json
import re
from collections import OrderedDict
from typing import List, Optional, Sequence

import torch

END_TOKEN = "<endoftext>"
TOOL_CALL = "<tool_call>"
_NUM_FIRST = re.compile(r"^ -?\d*\.?\d*$")
_NUM_NEXT = re.compile(r"^\d*\.?\d*$")


class _Runner:
    """Token önekinden (logit, cache) durumları; son birkaç durum saklanır."""

    def __init__(self, model, tok, keep: int = 6):
        self.model, self.tok, self.keep = model, tok, keep
        self.memo: "OrderedDict[tuple, tuple]" = OrderedDict()

    def encode(self, text: str) -> List[int]:
        return self.tok.encode(text).ids

    def state(self, ids: Sequence[int]):
        ids = tuple(ids)
        best = ()
        for key in self.memo:
            if len(key) > len(best) and ids[:len(key)] == key:
                best = key
        if best == ids:
            self.memo.move_to_end(best)
            return self.memo[best]
        if best:
            logits, cache = self.memo[best]
            for t in ids[len(best):]:  # cache varken model yalnız tek token kabul eder
                logits, cache = self.model.generate_step(torch.tensor([[t]]), cache)
        else:
            logits, cache = self.model.generate_step(torch.tensor([ids]))
        self.memo[ids] = (logits, cache)
        while len(self.memo) > self.keep:
            self.memo.popitem(last=False)
        return logits, cache

    def logprob(self, prefix: Sequence[int], cont: Sequence[int]) -> float:
        logits, cache = self.state(prefix)
        total = 0.0
        for i, t in enumerate(cont):
            total += float(torch.log_softmax(logits[0].float(), -1)[t])
            if i + 1 < len(cont):
                logits, cache = self.model.generate_step(torch.tensor([[t]]), cache)
        return total

    def choose(self, base: str, candidates: Sequence[str]) -> int:
        """base + aday metinlerinden olasılığı en yüksek olanın sırası (ortak önekten itibaren puanlanır)."""
        encs = [self.encode(base + c) for c in candidates]
        base_ids = self.encode(base)
        common = min(_common(e, base_ids) for e in encs)
        scores = [self.logprob(e[:common], e[common:]) for e in encs]
        return max(range(len(candidates)), key=scores.__getitem__)


def _common(a: Sequence[int], b: Sequence[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class ToolDecoder:
    def __init__(self, model, tok, max_calls: int = 3, max_text_tokens: int = 24):
        self.model, self.tok = model, tok
        self.max_calls, self.max_text_tokens = max_calls, max_text_tokens
        self.end_id = tok.token_to_id(END_TOKEN)
        self.call_id = tok.token_to_id(TOOL_CALL)
        self._num_first, self._num_next = self._number_tokens()

    def _number_tokens(self):
        first, nxt = [], []
        for i in range(self.tok.get_vocab_size()):
            s = self.tok.decode([i], skip_special_tokens=False)
            if s.strip(" -.") and _NUM_FIRST.match(s) or s == " -":
                first.append(i)
            if s and _NUM_NEXT.match(s):
                nxt.append(i)
        return torch.tensor(first), torch.tensor(nxt)

    # --- değer üreticileri ---------------------------------------------------------------------------
    def _number(self, run: _Runner, base: str, integer: bool):
        logits, cache = run.state(run.encode(base))
        text = ""
        for step in range(6):
            allowed = self._num_first if step == 0 else self._num_next
            lg = logits[0].float()
            best_allowed = int(allowed[lg[allowed].argmax()])
            if step > 0 and int(lg.argmax()) != best_allowed:
                break  # en olası token sayıyı sürdürmüyor: model sayıyı bitirmek istiyor
            piece = self.tok.decode([best_allowed], skip_special_tokens=False)
            if integer and "." in piece:
                break
            text += piece
            logits, cache = self.model.generate_step(torch.tensor([[best_allowed]]), cache)
        text = text.strip()
        try:
            return int(text) if integer else (int(text) if re.fullmatch(r"-?\d+", text) else float(text))
        except ValueError:
            return 0

    def _string(self, run: _Runner, base: str) -> str:
        logits, cache = run.state(run.encode(base))
        out: List[int] = []
        for _ in range(self.max_text_tokens):
            nxt = int(logits[0].argmax())
            if nxt in (self.end_id, self.call_id):
                break
            out.append(nxt)
            text = self.tok.decode(out, skip_special_tokens=False)
            if '"' in text:
                return text.split('"')[0]
            logits, cache = self.model.generate_step(torch.tensor([[nxt]]), cache)
        return self.tok.decode(out, skip_special_tokens=False).split('"')[0]

    def _value(self, run: _Runner, base: str, spec: dict):
        """base `"anahtar":` ile biter; şemaya uygun değeri döner."""
        if "enum" in spec:
            opts = list(spec["enum"])
            i = run.choose(base, [" " + json.dumps(o, ensure_ascii=False) for o in opts])
            return opts[i]
        kind = spec.get("type", "string")
        if kind in ("integer", "number"):
            return self._number(run, base, kind == "integer")
        if kind == "boolean":
            return [True, False][run.choose(base, [" true", " false"])]
        return self._string(run, base + ' "')

    # --- çağrı ---------------------------------------------------------------------------------------
    def _call(self, run: _Runner, base: str, tools: Sequence[dict]):
        names = [t["name"] for t in tools]
        head = base + '{"name": "'
        name = names[run.choose(head, [n + '"' for n in names])]
        params = next(t for t in tools if t["name"] == name).get("parameters", {})
        props, required = params.get("properties", {}), set(params.get("required", []))
        args: dict = {}
        text = head + name + '", "arguments": {'
        keys = list(props)
        for j, key in enumerate(keys):
            sep = ", " if args else ""
            if key not in required:
                skip = f'{sep}"{keys[j + 1]}":' if j + 1 < len(keys) else "}}"
                if run.choose(text, [f'{sep}"{key}":', skip]) == 1:
                    continue
            text += f'{sep}"{key}":'
            args[key] = self._value(run, text, props[key])
            text += " " + json.dumps(args[key], ensure_ascii=False)
        return {"name": name, "arguments": args}, text + "}}"

    @torch.inference_mode()
    def reply(self, prompt: str, tools: Sequence[dict], max_new: int = 120) -> str:
        """`prompt` `<assistant>` ile biter. Araç çağrısıysa şemaya bağlı, değilse açgözlü cevap döner."""
        run = _Runner(self.model, self.tok)
        ids = run.encode(prompt)
        logits, cache = run.state(ids)
        if not tools or int(logits[0].argmax()) != self.call_id:
            return self._greedy(logits, cache, len(ids), max_new)
        calls, text = [], prompt + TOOL_CALL
        for _ in range(self.max_calls):
            call, text = self._call(run, text, tools)
            calls.append(call)
            if run.choose(text, ["\n" + TOOL_CALL, END_TOKEN]) == 1:
                break
            text += "\n" + TOOL_CALL
        return "\n".join(TOOL_CALL + json.dumps(c, ensure_ascii=False) for c in calls)

    def _greedy(self, logits, cache, used: int, max_new: int) -> str:
        out: List[int] = []
        for _ in range(min(max_new, self.model.max_seq - used)):
            nxt = int(logits[0].argmax())
            if nxt == self.end_id:
                break
            out.append(nxt)
            logits, cache = self.model.generate_step(torch.tensor([[nxt]]), cache)
        return self.tok.decode(out, skip_special_tokens=False)


def constrained_tool_reply(model, tok, prompt: str, tools: Sequence[dict], decoder: Optional[ToolDecoder] = None) -> str:
    return (decoder or ToolDecoder(model, tok)).reply(prompt, tools)
