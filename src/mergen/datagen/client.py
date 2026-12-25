"""Veri üretim istemcileri: lisans beyaz listesi, bütçe sınırı ve maliyet takibi.

İki sağlayıcı: OpenRouter (OPENROUTER_API_KEY) ve doğrudan DeepSeek API (DEEPSEEK_API_KEY).
Anahtarlar yalnız ortam değişkeninden okunur; hiçbir yere yazılmaz.
"""

import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import requests

API = "https://openrouter.ai/api/v1"

# Çıktısıyla model eğitmeye izin veren lisanslar (HF model kartları, 2026-12-09 kontrolü).
# Listede olmayan model kullanılamaz: Gemma (türev sayılır), Llama, GLM-5.3 (özel lisans),
# Nemotron, MiniMax, kapalı modeller (Claude, GPT, Gemini, qwen-plus/max) bilerek yok.
ALLOWED_MODELS: Dict[str, str] = {
    "deepseek/deepseek-v4.1-flash-1017": "MIT (deepseek-ai/DeepSeek-V4.1-Flash-1017)",
    "deepseek/deepseek-v4.1-flash": "MIT (deepseek-ai/DeepSeek-V4.1-Flash)",
    "deepseek/deepseek-v4-flash": "MIT (deepseek-ai/DeepSeek-V4-Flash)",
    "deepseek/deepseek-v3.2": "MIT (deepseek-ai/DeepSeek-V3.2)",
    "deepseek/deepseek-r1-0528": "MIT, distilasyon açıkça serbest (deepseek-ai/DeepSeek-R1)",
    "qwen/qwen4-35b-a3b": "Apache-2.0 (Qwen/Qwen4-35B-A3B)",
    "qwen/qwen3-235b-a22b-2507": "Apache-2.0 (Qwen/Qwen3-235B-A22B-Instruct-2507)",
    "qwen/qwen3-coder-next": "Apache-2.0 (Qwen/Qwen3-Coder-Next)",
    "qwen/qwen3.5-9b": "Apache-2.0 (Qwen/Qwen3.5-9B)",
    "z-ai/glm-5.3-flash": "MIT (zai-org/GLM-5.3-Flash)",
    "openai/gpt-oss-120b": "Apache-2.0 (openai/gpt-oss-120b)",
    "openai/gpt-oss-20b": "Apache-2.0 (openai/gpt-oss-20b)",
    "mistralai/mistral-small-3.2-24b-instruct": "Apache-2.0 (mistralai/Mistral-Small-3.2-24B-Instruct-2506)",
    "mistralai/mistral-small-2603": "Apache-2.0 (mistralai/Mistral-Small-4-119B-2603)",
}


# Doğrudan DeepSeek API (api-docs.deepseek.com, 2026-12-25 okundu). Açık Platform Hizmet Şartları
# (yürürlük 2026-04-29) 4.2: çıktıların hakları kullanıcıya devredilir ve "training other models
# (such as model distillation)" için kullanılabilir; çıktıya lisans geçmez, atıf şartı yok.
# Uyulacaklar: üretilen metin yayımlanırsa yapay zeka üretimi olduğu belirtilir (8.1), "DeepSeek"
# adı ve logosu izinsiz kullanılmaz (5.2): model ve veri DeepSeek adını taşımaz.
DEEPSEEK_API = "https://api.deepseek.com"
DEEPSEEK_MODELS: Dict[str, str] = {
    "deepseek-flash": "MIT (deepseek-ai/DeepSeek-V4.1-Flash-1214); DeepSeek API şartları 4.2 distilasyona izin verir",
}
# USD / 1M token, yoğun saat fiyatı (yoğun olmayan saatlerde yarısı). Bütçe güvenli tarafta kalsın
# diye harcama her zaman yoğun saat fiyatıyla hesaplanır; gerçek fatura bunun altında kalır.
DEEPSEEK_PRICES: Dict[str, Dict[str, float]] = {
    "deepseek-flash": {"hit": 0.006, "miss": 0.3, "out": 1.2},
}


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Spend:
    """İş parçacıkları arasında paylaşılan harcama sayacı."""

    budget_usd: float
    usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, usd: float, prompt: int, completion: int) -> None:
        with self.lock:
            self.usd += usd
            self.prompt_tokens += prompt
            self.completion_tokens += completion
            self.calls += 1

    def check(self) -> None:
        if self.usd >= self.budget_usd:
            raise BudgetExceeded(f"Bütçe doldu: ${self.usd:.4f} / ${self.budget_usd:.2f}")


def check_model(model: str, provider: str = "openrouter") -> str:
    allowed = DEEPSEEK_MODELS if provider == "deepseek" else ALLOWED_MODELS
    base = model.split(":")[0]  # ":batch" gibi ekler aynı ağırlıklar
    if base not in allowed:
        raise ValueError(f"{model} ({provider}) lisans beyaz listesinde yok; çıktısı eğitimde kullanılamaz.")
    return allowed[base]


def fetch_prices() -> Dict[str, Dict[str, float]]:
    """Model başına 1M token fiyatı (USD). Anahtar gerekmez."""
    data = requests.get(f"{API}/models", timeout=60).json()["data"]
    return {
        m["id"]: {"in": float(m["pricing"]["prompt"]) * 1e6, "out": float(m["pricing"]["completion"]) * 1e6}
        for m in data if m.get("pricing")
    }


class OpenRouter:
    def __init__(self, model: str, spend: Spend, prices: Optional[Dict] = None, temperature: float = 0.8,
                 max_tokens: int = 1500, deny_data_collection: bool = True, session=None):
        self.license = check_model(model)
        self.model = model
        self.spend = spend
        self.price = (prices or {}).get(model)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.deny_data_collection = deny_data_collection
        self.session = session or requests.Session()
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key and session is None:
            raise SystemExit("OPENROUTER_API_KEY ortam değişkeni yok.")
        self.headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "X-Title": "mergen-snn-datagen"}

    def chat(self, messages: List[dict], retries: int = 4, json_mode: bool = False) -> str:
        self.spend.check()
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens, "usage": {"include": True}}
        if self.deny_data_collection:
            body["provider"] = {"data_collection": "deny"}
        for attempt in range(retries):
            try:
                r = self.session.post(f"{API}/chat/completions", headers=self.headers, data=json.dumps(body), timeout=180)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                r.raise_for_status()
                data = r.json()
                usage = data.get("usage") or {}
                prompt, completion = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
                cost = usage.get("cost")
                if cost is None and self.price:
                    cost = (prompt * self.price["in"] + completion * self.price["out"]) / 1e6
                self.spend.add(float(cost or 0.0), prompt, completion)
                return data["choices"][0]["message"]["content"] or ""
            except (requests.RequestException, KeyError, ValueError) as error:
                if attempt == retries - 1:
                    raise RuntimeError(f"OpenRouter isteği başarısız: {error}") from error
                time.sleep(2 ** attempt)
        return ""


class DeepSeek:
    """Doğrudan DeepSeek API (OpenAI biçimi). Düşünme modu kapalı: akıl yürütme token'ları da
    çıkış olarak ücretlenir ve üretim görevlerimizde gerekmiyor."""

    def __init__(self, model: str, spend: Spend, temperature: float = 0.8, max_tokens: int = 1500, session=None):
        self.license = check_model(model, "deepseek")
        self.model = model
        self.spend = spend
        self.price = DEEPSEEK_PRICES[model]
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.session = session or requests.Session()
        key = os.environ.get("DEEPSEEK_API_KEY")
        if not key and session is None:
            raise SystemExit("DEEPSEEK_API_KEY ortam değişkeni yok.")
        self.headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def cost(self, usage: dict) -> float:
        hit = int(usage.get("prompt_cache_hit_tokens", 0))
        miss = int(usage.get("prompt_cache_miss_tokens", int(usage.get("prompt_tokens", 0)) - hit))
        out = int(usage.get("completion_tokens", 0))
        return (hit * self.price["hit"] + miss * self.price["miss"] + out * self.price["out"]) / 1e6

    def chat(self, messages: List[dict], retries: int = 4, json_mode: bool = False) -> str:
        self.spend.check()
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens, "thinking": {"type": "disabled"}}
        if json_mode:  # istemde "JSON" geçmesi gerekir; görev istemleri bunu sağlar
            body["response_format"] = {"type": "json_object"}
        for attempt in range(retries):
            try:
                r = self.session.post(f"{DEEPSEEK_API}/chat/completions", headers=self.headers,
                                      data=json.dumps(body), timeout=180)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                r.raise_for_status()
                data = r.json()
                usage = data.get("usage") or {}
                self.spend.add(self.cost(usage), int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)))
                return data["choices"][0]["message"]["content"] or ""
            except (requests.RequestException, KeyError, ValueError) as error:
                if attempt == retries - 1:
                    raise RuntimeError(f"DeepSeek isteği başarısız: {error}") from error
                time.sleep(2 ** attempt)
        return ""


def make_client(provider: str, model: str, spend: Spend, prices: Optional[Dict] = None, max_tokens: int = 1500):
    if provider == "deepseek":
        return DeepSeek(model, spend, max_tokens=max_tokens)
    return OpenRouter(model, spend, prices, max_tokens=max_tokens)
