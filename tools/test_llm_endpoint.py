from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path


def load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def request(method: str, url: str, headers: dict[str, str], body: bytes | None = None):
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status, resp.read().decode("utf-8", "replace")


def show(title: str, status, body: str) -> None:
    print(f"\n== {title}")
    print(f"status: {status}")
    print(body[:2000])


def main() -> None:
    load_dotenv()
    key = os.getenv("LLM_KEY") or os.getenv("OPENAI_API_KEY")
    model = os.getenv("LLM_MODEL", "deepseek-v4-flash")
    base_url = os.getenv("LLM_URL") or os.getenv("LOCAL_BASE_URL")
    if not key or not base_url:
        raise SystemExit("Missing LLM_KEY/OPENAI_API_KEY or LLM_URL/LOCAL_BASE_URL")

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "Mozilla/5.0",
    }

    print("Testing base URL:", base_url)
    print("Testing model:", model)

    try:
        status, body = request("GET", f"{base_url}/models", headers)
        show("GET /models", status, body)
    except urllib.error.HTTPError as exc:
        show("GET /models", exc.code, exc.read().decode("utf-8", "replace"))
    except Exception as exc:
        show("GET /models", type(exc).__name__, str(exc))

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: ok"}],
        "temperature": 0,
        "max_tokens": 16,
    }
    try:
        status, body = request(
            "POST",
            f"{base_url}/chat/completions",
            headers,
            json.dumps(payload).encode("utf-8"),
        )
        show("POST /chat/completions", status, body)
    except urllib.error.HTTPError as exc:
        show("POST /chat/completions", exc.code, exc.read().decode("utf-8", "replace"))
    except Exception as exc:
        show("POST /chat/completions", type(exc).__name__, str(exc))


if __name__ == "__main__":
    main()
