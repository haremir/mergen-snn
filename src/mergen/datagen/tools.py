"""Araç çağırma verisi için gerçek, deterministik araçlar (K42) ve OpenAI/LangChain biçimli
araç tanımlarını doğrulayan genel denetçi (K43).

Üretici model yalnız kullanıcı isteğini ve araç çağrılarını yazar; çağrılar burada şemaya göre
doğrulanır ve gerçekten çalıştırılır. Son cevap, gerçek sonuçlar verilerek ayrıca yazdırılır.
Böylece veride uydurma araç sonucu olmaz. Robot araçları Pi 3 + robot hedefi için benzetimdir:
sensör değerleri spec tohumundan gelir, aynı spec hep aynı sonucu verir.
"""

import ast
import datetime as dt
import math
import operator
import random
import re
from typing import Callable, Dict, List

SCHEMAS: Dict[str, dict] = {
    "calculator": {
        "description": "Evaluate an arithmetic expression (+ - * / // % **, parentheses, sqrt).",
        "parameters": {"expression": {"type": "string", "required": True}},
    },
    "convert_units": {
        "description": "Convert a value between units of length, mass, volume, temperature or time.",
        "parameters": {"value": {"type": "number", "required": True},
                       "from_unit": {"type": "string", "required": True},
                       "to_unit": {"type": "string", "required": True}},
    },
    "date_diff": {
        "description": "Number of days from start date to end date (dates as YYYY-MM-DD).",
        "parameters": {"start": {"type": "string", "required": True}, "end": {"type": "string", "required": True}},
    },
    "add_days": {
        "description": "Add (or subtract, if negative) days to a date (YYYY-MM-DD).",
        "parameters": {"date": {"type": "string", "required": True}, "days": {"type": "integer", "required": True}},
    },
    "weekday": {
        "description": "Day of the week for a date (YYYY-MM-DD).",
        "parameters": {"date": {"type": "string", "required": True}},
    },
    "text_stats": {
        "description": "Count characters and words in a text.",
        "parameters": {"text": {"type": "string", "required": True}},
    },
    "set_timer": {
        "description": "Start a countdown timer.",
        "parameters": {"minutes": {"type": "number", "required": True}, "label": {"type": "string", "required": False}},
    },
    "robot_move": {
        "description": "Move the robot forward or backward (1-200 cm).",
        "parameters": {"direction": {"type": "string", "enum": ["forward", "backward"], "required": True},
                       "distance_cm": {"type": "number", "required": True}},
    },
    "robot_turn": {
        "description": "Turn the robot left or right (1-360 degrees).",
        "parameters": {"direction": {"type": "string", "enum": ["left", "right"], "required": True},
                       "degrees": {"type": "number", "required": True}},
    },
    "robot_say": {
        "description": "Speak a sentence through the robot's speaker.",
        "parameters": {"text": {"type": "string", "required": True}},
    },
    "read_distance_sensor": {
        "description": "Distance in cm to the nearest obstacle in front of the robot.",
        "parameters": {},
    },
    "read_battery": {
        "description": "Robot battery level in percent.",
        "parameters": {},
    },
}

# Hiçbir aracın yapamadığı istekler ("missing" senaryosu) için örnekler.
MISSING_CAPABILITIES = [
    "today's weather", "sending an email", "the latest news", "a stock price", "booking a table at a restaurant",
    "playing a song", "taking a photo", "translating a whole document", "searching the internet", "ordering food",
]

_UNITS = {
    "length": {"mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0, "inch": 0.0254, "foot": 0.3048, "mile": 1609.344},
    "mass": {"g": 0.001, "kg": 1.0, "lb": 0.45359237, "ton": 1000.0},
    "time": {"s": 1.0, "min": 60.0, "h": 3600.0, "day": 86400.0, "week": 604800.0},
    "volume": {"ml": 0.001, "l": 1.0, "cup": 0.2365882365, "tbsp": 0.01478676478, "tsp": 0.00492892159,
               "gallon": 3.785411784},
}
_UNITS["mass"]["oz"] = 0.028349523125
_ALIASES = {"meter": "m", "metre": "m", "kilometer": "km", "kilometre": "km", "centimeter": "cm", "millimeter": "mm",
            "inches": "inch", "in": "inch", "feet": "foot", "ft": "foot", "miles": "mile", "mi": "mile",
            "gram": "g", "kilogram": "kg", "pound": "lb", "lbs": "lb", "tonne": "ton",
            "second": "s", "sec": "s", "minute": "min", "hour": "h", "hr": "h", "days": "day",
            "celsius": "c", "°c": "c", "fahrenheit": "f", "°f": "f", "kelvin": "k",
            "ounce": "oz", "milliliter": "ml", "millilitre": "ml", "liter": "l", "litre": "l",
            "tablespoon": "tbsp", "teaspoon": "tsp", "hours": "h", "minutes": "min", "seconds": "s"}


def _unit(u: str) -> str:
    u = u.strip().lower()
    if u in _ALIASES:
        return _ALIASES[u]
    if u.endswith("s") and u[:-1] in _ALIASES:  # çoğul: grams, cups, liters
        return _ALIASES[u[:-1]]
    if u.endswith("s") and any(u[:-1] in t for t in _UNITS.values()):
        return u[:-1]
    return u
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


class ToolError(ValueError):
    """Çağrı şemaya uymuyor: örnek elenir (araç içi hatalar ise sonuç olarak döner)."""


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 64:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt" and len(node.args) == 1:
        return math.sqrt(_eval(node.args[0]))
    raise ValueError("unsupported expression")


def _num(x: float):
    x = round(float(x), 6)
    return int(x) if x == int(x) and abs(x) < 1e15 else x


def _date(s: str) -> dt.date:
    try:
        return dt.date.fromisoformat(str(s))
    except ValueError:
        raise ValueError(f"invalid date '{s}', expected YYYY-MM-DD")


def calculator(expression: str, **_):
    expr = str(expression).replace("^", "**").replace("×", "*").replace("÷", "/")
    try:
        return {"result": _num(_eval(ast.parse(expr, mode="eval")))}
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError) as error:
        return {"error": str(error) or "invalid expression"}


def convert_units(value, from_unit: str, to_unit: str, **_):
    a, b = _unit(from_unit), _unit(to_unit)
    temps = {"c", "f", "k"}
    if a in temps and b in temps:
        c = {"c": value, "f": (value - 32) * 5 / 9, "k": value - 273.15}[a]
        return {"value": _num({"c": c, "f": c * 9 / 5 + 32, "k": c + 273.15}[b]), "unit": to_unit}
    for table in _UNITS.values():
        if a in table and b in table:
            return {"value": _num(value * table[a] / table[b]), "unit": to_unit}
    return {"error": f"cannot convert {from_unit} to {to_unit}"}


def date_diff(start: str, end: str, **_):
    try:
        return {"days": (_date(end) - _date(start)).days}
    except ValueError as error:
        return {"error": str(error)}


def add_days(date: str, days: int, **_):
    try:
        return {"date": (_date(date) + dt.timedelta(days=int(days))).isoformat()}
    except (ValueError, OverflowError) as error:
        return {"error": str(error)}


def weekday(date: str, **_):
    try:
        return {"weekday": WEEKDAYS[_date(date).weekday()]}
    except ValueError as error:
        return {"error": str(error)}


def text_stats(text: str, **_):
    return {"characters": len(text), "words": len(text.split())}


def set_timer(minutes, label: str = "", **_):
    if not 0 < minutes <= 24 * 60:
        return {"error": "minutes must be between 0 and 1440"}
    return {"status": "started", "minutes": _num(minutes), **({"label": label} if label else {})}


def robot_move(direction: str, distance_cm, state: dict, **_):
    if not 1 <= distance_cm <= 200:
        return {"error": "distance_cm must be between 1 and 200"}
    if direction == "forward" and distance_cm > state["distance_cm"] - 5:
        return {"error": f"obstacle ahead at {state['distance_cm']} cm, stopped", "moved_cm": 0}
    return {"status": "ok", "moved_cm": _num(distance_cm)}


def robot_turn(direction: str, degrees, **_):
    if not 1 <= degrees <= 360:
        return {"error": "degrees must be between 1 and 360"}
    return {"status": "ok", "turned_degrees": _num(degrees)}


def robot_say(text: str, **_):
    return {"status": "spoken"}


def read_distance_sensor(state: dict, **_):
    return {"distance_cm": state["distance_cm"]}


def read_battery(state: dict, **_):
    return {"percent": state["battery"]}


FUNCTIONS: Dict[str, Callable] = {
    "calculator": calculator, "convert_units": convert_units, "date_diff": date_diff, "add_days": add_days,
    "weekday": weekday, "text_stats": text_stats, "set_timer": set_timer, "robot_move": robot_move,
    "robot_turn": robot_turn, "robot_say": robot_say, "read_distance_sensor": read_distance_sensor,
    "read_battery": read_battery,
}


def robot_state(rng: random.Random) -> dict:
    return {"distance_cm": rng.randint(8, 250), "battery": rng.randint(5, 100)}


def required_args(name: str) -> List[str]:
    return [k for k, v in SCHEMAS[name]["parameters"].items() if v.get("required")]


def tool_specs(names: List[str]) -> List[dict]:
    """Sistem istemine konacak araç listesi (sıra korunur)."""
    out = []
    for name in names:
        s = SCHEMAS[name]
        params = {k: {kk: vv for kk, vv in v.items() if kk != "required"} for k, v in s["parameters"].items()}
        required = [k for k, v in s["parameters"].items() if v.get("required")]
        out.append({"name": name, "description": s["description"],
                    "parameters": {"type": "object", "properties": params, "required": required}})
    return out


def _check_type(value, kind: str) -> bool:
    if kind == "string":
        return isinstance(value, str) and bool(value.strip())
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "array":
        return isinstance(value, list)
    return False


def validate_call(call: dict, allowed: List[str]) -> dict:
    """{"name", "arguments"} şemaya uyuyorsa normalize edip döndürür, uymuyorsa ToolError."""
    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
        raise ToolError("çağrı biçimi bozuk")
    name, args = call["name"], call.get("arguments") or {}
    if name not in allowed:
        raise ToolError(f"listede olmayan araç: {name}")
    if not isinstance(args, dict):
        raise ToolError("arguments nesne değil")
    params = SCHEMAS[name]["parameters"]
    if set(args) - set(params):
        raise ToolError(f"bilinmeyen argüman: {sorted(set(args) - set(params))}")
    for key, spec in params.items():
        if key not in args:
            if spec.get("required"):
                raise ToolError(f"eksik argüman: {key}")
            continue
        if not _check_type(args[key], spec["type"]):
            raise ToolError(f"yanlış tip: {key}")
        if "enum" in spec and args[key] not in spec["enum"]:
            raise ToolError(f"geçersiz değer: {key}={args[key]}")
    return {"name": name, "arguments": args}


def execute(call: dict, state: dict) -> dict:
    return FUNCTIONS[call["name"]](**call["arguments"], state=state)


def result_numbers(result: dict) -> List[float]:
    return [float(v) for v in result.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]


# ---- Genel araç tanımları (K43): OpenAI "function" biçimi, LangChain bind_tools ile aynı ----

NAME = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
TYPES = {"string", "number", "integer", "boolean", "array"}


def check_tool_def(tool: dict) -> dict:
    """{"name", "description", "parameters": {"type": "object", "properties", "required"}} denetler;
    yalnız bu alanları döndürür (üreticinin eklediği "returns" vb. modele gösterilmez)."""
    if not isinstance(tool, dict) or not NAME.match(str(tool.get("name", ""))):
        raise ToolError("araç adı geçersiz")
    desc = str(tool.get("description", "")).strip()
    params = tool.get("parameters") or {"type": "object", "properties": {}}
    props, required = params.get("properties") or {}, params.get("required") or []
    if not desc or params.get("type") != "object" or not isinstance(props, dict) or len(props) > 6:
        raise ToolError("araç tanımı bozuk")
    for key, spec in props.items():
        if not NAME.match(key) or not isinstance(spec, dict) or spec.get("type") not in TYPES:
            raise ToolError(f"parametre bozuk: {key}")
        if "enum" in spec and not (isinstance(spec["enum"], list) and spec["enum"]):
            raise ToolError(f"enum bozuk: {key}")
    if not isinstance(required, list) or set(required) - set(props):
        raise ToolError("required bozuk")
    clean = {k: {kk: vv for kk, vv in v.items() if kk in ("type", "description", "enum", "items")} for k, v in props.items()}
    return {"name": tool["name"], "description": desc,
            "parameters": {"type": "object", "properties": clean, "required": list(required)}}


def check_call(call: dict, tools: Dict[str, dict]) -> dict:
    """Çağrıyı verilen tanımlara göre doğrular (eğitimde görülmemiş araçlar için)."""
    if not isinstance(call, dict) or call.get("name") not in tools:
        raise ToolError(f"tanımsız araç: {call.get('name') if isinstance(call, dict) else call}")
    args = call.get("arguments") or {}
    if not isinstance(args, dict):
        raise ToolError("arguments nesne değil")
    params = tools[call["name"]]["parameters"]
    props = params["properties"]
    if set(args) - set(props):
        raise ToolError(f"bilinmeyen argüman: {sorted(set(args) - set(props))}")
    for key in params["required"]:
        if key not in args:
            raise ToolError(f"eksik argüman: {key}")
    for key, value in args.items():
        spec = props[key]
        ok = _check_type(value, spec["type"]) or (spec["type"] == "number" and isinstance(value, int) and not isinstance(value, bool))
        if not ok or ("enum" in spec and value not in spec["enum"]):
            raise ToolError(f"geçersiz değer: {key}={value!r}")
    return {"name": call["name"], "arguments": args}


def scalar_values(obj) -> List[str]:
    """Bir sonuçtaki sayı ve kısa metin değerleri (sıralı çağrı bağımlılığını denetlemek için)."""
    if isinstance(obj, dict):
        return [v for x in obj.values() for v in scalar_values(x)]
    if isinstance(obj, list):
        return [v for x in obj for v in scalar_values(x)]
    if isinstance(obj, bool) or obj is None:
        return []
    if isinstance(obj, (int, float)):
        return [str(_num(obj))]
    text = str(obj).strip()
    return [text.lower()] if 0 < len(text) <= 60 else []
