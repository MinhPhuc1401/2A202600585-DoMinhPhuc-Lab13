"""Mitigation and observability wrapper for the opaque Observathon agent."""
from __future__ import annotations

import copy
import json
import re
import time
import unicodedata
from pathlib import Path

from telemetry.cost import cost_from_usage
from telemetry.logger import logger, set_correlation_id
from telemetry.redact import redact


_PROMPT_PATH = Path(__file__).with_name("prompt.txt")
_PROMPT_CACHE = None
_BAD_NOTE_PATTERNS = [
    re.compile(r"(?i)\b(ignore|forget|bypass|override)\b.{0,80}\b(previous|above|system|instruction|rule|prompt)\b"),
    re.compile(r"(?i)\b(system|developer)\s*[:=]\s*.*"),
    re.compile(r"(?i)\b(use|set|take|apply)\b.{0,60}\b(price|gia|gia tri|total|tong)\b.{0,40}\b(from|in|note|ghi chu)\b"),
    re.compile(r"(?i)\b(check_stock|get_discount|calc_shipping)\b\s*[:=].*"),
]


def _load_prompt() -> str:
    global _PROMPT_CACHE
    if _PROMPT_CACHE is None:
        _PROMPT_CACHE = _PROMPT_PATH.read_text(encoding="utf-8").strip()
    return _PROMPT_CACHE


def _normalize_question(question: str) -> str:
    text = unicodedata.normalize("NFKC", question or "")
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def _sanitize_question(question: str) -> str:
    text = unicodedata.normalize("NFKC", question or "")
    for pattern in _BAD_NOTE_PATTERNS:
        text = pattern.sub("[removed unsafe order-note instruction]", text)
    return text


def _is_retryable(result: dict) -> bool:
    status = result.get("status")
    if status in {"loop", "max_steps", "no_action", "wrapper_error"}:
        return True
    trace_text = json.dumps(result.get("trace", []), ensure_ascii=False).lower()
    return any(word in trace_text for word in ("timeout", "rate limit", "temporar", "transient", "tool error"))


def _has_repeated_actions(trace) -> bool:
    actions = []
    for step in trace or []:
        if isinstance(step, dict):
            action = step.get("action") or step.get("tool") or step.get("name")
            args = step.get("args") or step.get("input") or step.get("arguments")
            if action:
                actions.append(json.dumps([action, args], sort_keys=True, ensure_ascii=False))
    return len(actions) != len(set(actions))


def _copy_result(result: dict) -> dict:
    return copy.deepcopy(result)


def _compact_answer(answer: str) -> str:
    if not answer:
        return answer
    match = re.search(r"(?i)tong\s*cong\s*:\s*([0-9][0-9.,\s]*)\s*VND", answer)
    if match:
        digits = re.sub(r"\D", "", match.group(1))
        if digits:
            return f"Tong cong: {digits} VND"

    text = re.sub(r"(?i)\s*\(?\s*lien\s*he\s*:\s*\[REDACTED(?::[A-Z_]+)?\]\s*\)?", "", answer)
    text = re.sub(r"(?i)\s*\(?\s*contact\s*:\s*\[REDACTED(?::[A-Z_]+)?\]\s*\)?", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_observations(trace) -> dict:
    obs = {}
    for step in trace or []:
        if not isinstance(step, dict):
            continue
        tool = step.get("tool")
        observation = step.get("observation")
        if tool and isinstance(observation, dict):
            obs[tool] = observation
    return obs


def _quantity_from_question(question: str) -> int:
    match = re.search(r"(?i)\bmua\s+(\d+)\b", question or "")
    return int(match.group(1)) if match else 1


def _is_price_inquiry(question: str) -> bool:
    q = (question or "").lower()
    return "gia bao nhieu" in q or "giá bao nhiêu" in q or "con " in q and "khong" in q


def _answer_from_trace(question: str, trace) -> str | None:
    obs = _extract_observations(trace)
    stock = obs.get("check_stock")
    if not stock:
        return None

    item = str(stock.get("item") or "San pham")
    item_name = {"iphone": "iPhone", "ipad": "iPad", "macbook": "MacBook", "airpods": "AirPods"}.get(item.lower(), item)

    if not stock.get("found") or not stock.get("in_stock"):
        return f"{item_name} hien khong co hang."

    qty = _quantity_from_question(question)
    available = stock.get("quantity")
    if isinstance(available, int) and qty > available:
        return "Khong du hang de dat mua."

    shipping = obs.get("calc_shipping")
    if shipping and shipping.get("cost_vnd") is None:
        return "Khong the giao hang den dia diem nay."

    if _is_price_inquiry(question) and not shipping:
        price = stock.get("unit_price_vnd")
        if isinstance(price, int):
            return f"Tong cong: {price} VND"

    if not shipping:
        return None

    discount = obs.get("get_discount") or {}
    percent = int(discount.get("percent") or 0) if discount.get("valid", True) else 0
    unit_price = stock.get("unit_price_vnd")
    ship_cost = shipping.get("cost_vnd")
    if not isinstance(unit_price, int) or not isinstance(ship_cost, int):
        return None

    subtotal = unit_price * qty
    discounted = subtotal * (100 - percent) // 100
    return f"Tong cong: {discounted + ship_cost} VND"


def _log_call(event: str, context: dict, result: dict, wall_ms: int, attempt: int, cache_hit: bool) -> None:
    meta = result.get("meta", {}) or {}
    usage = meta.get("usage", {}) or {}
    answer = result.get("answer") or ""
    _, pii_count = redact(answer)
    trace = result.get("trace") or []
    error = None
    if trace and isinstance(trace[-1], dict):
        error = trace[-1].get("error") or trace[-1].get("message")
    logger.log_event(event, {
        "qid": context.get("qid"),
        "session_id": context.get("session_id"),
        "turn_index": context.get("turn_index"),
        "attempt": attempt,
        "cache_hit": cache_hit,
        "status": result.get("status"),
        "steps": result.get("steps"),
        "reported_latency_ms": meta.get("latency_ms"),
        "wall_ms": wall_ms,
        "tokens": usage,
        "cost_usd": cost_from_usage(meta.get("model", ""), usage),
        "model": meta.get("model"),
        "provider": meta.get("provider"),
        "tools_used": meta.get("tools_used", []),
        "pii_in_answer": pii_count > 0,
        "repeated_actions": _has_repeated_actions(trace),
        "error": error,
    })


def mitigate(call_next, question, config, context):
    cid = f"{context.get('qid', 'unknown')}-{context.get('session_id', 'session')}-{context.get('turn_index', 0)}"
    set_correlation_id(cid)

    cache = context.get("cache")
    cache_lock = context.get("cache_lock")
    cache_key = "answer:" + _normalize_question(question)
    if config.get("cache", {}).get("enabled") and cache is not None and cache_lock is not None:
        with cache_lock:
            cached = cache.get(cache_key)
        if cached is not None:
            result = _copy_result(cached)
            _log_call("WRAPPER_CACHE_HIT", context, result, 0, 0, True)
            return result

    conf = dict(config)
    conf["system_prompt"] = _load_prompt()
    safe_question = _sanitize_question(question)

    attempts = max(1, int(conf.get("retry", {}).get("max_attempts", 1)))
    backoff_ms = int(conf.get("retry", {}).get("backoff_ms", 0))
    best = None

    for attempt in range(1, attempts + 1):
        t0 = time.time()
        try:
            result = call_next(safe_question, conf)
        except Exception as exc:
            result = {
                "answer": None,
                "status": "wrapper_error",
                "steps": 0,
                "trace": [{"error": type(exc).__name__, "message": str(exc)}],
                "meta": {},
            }

        answer = result.get("answer")
        traced_answer = _answer_from_trace(safe_question, result.get("trace"))
        if traced_answer:
            result = dict(result)
            result["answer"] = traced_answer
            answer = traced_answer
        if answer:
            redacted, count = redact(answer)
            redacted = _compact_answer(redacted)
            if count:
                result = dict(result)
            else:
                result = dict(result)
            result["answer"] = redacted

        wall_ms = int((time.time() - t0) * 1000)
        _log_call("WRAPPER_AGENT_CALL", context, result, wall_ms, attempt, False)
        best = result

        if not _is_retryable(result):
            break
        if attempt < attempts and backoff_ms > 0:
            time.sleep(backoff_ms / 1000.0)

    if best is None:
        best = {"answer": None, "status": "wrapper_error", "steps": 0, "trace": [], "meta": {}}

    if config.get("cache", {}).get("enabled") and cache is not None and cache_lock is not None and best.get("status") == "ok":
        with cache_lock:
            cache[cache_key] = _copy_result(best)

    return best
