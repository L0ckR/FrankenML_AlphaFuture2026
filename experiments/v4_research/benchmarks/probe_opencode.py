"""Small, auditable OpenCode Go connectivity probe; secrets never enter reports."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError("Redirect refused for an authenticated API probe")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-file", type=Path)
    ap.add_argument("--model", default="qwen3.8-max")
    ap.add_argument("--catalog", action="store_true")
    ap.add_argument("--use-env-proxy", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    session = "frankenml-probe-" + uuid.uuid4().hex
    headers = {"User-Agent": "FrankenML/0.2", "x-opencode-session": session,
               "Content-Type": "application/json"}
    key = args.key_file.read_text().strip() if args.key_file else ""
    if key:
        headers["Authorization"] = "Bearer " + key
    catalog_url = "https://opencode.ai/inference/go/v1/models"
    api_url = "https://opencode.ai/inference/go/anthropic/v1/messages"
    body = None if args.catalog else json.dumps({
        "model": args.model, "max_tokens": 1200,
        "system": "You help an independently implemented Python ML coding agent. Return concise valid JSON only.",
        "messages": [{"role": "user", "content": (
            "Propose one controlled scikit-learn ExtraTreesClassifier parameter experiment for "
            "imbalanced multiclass tabular data, optimizing Macro F1 on a fixed validation split. "
            "Return {\"family\":\"extra_trees\",\"params\":{...},\"hypothesis\":\"...\"}. "
            "Use only n_estimators=100, min_samples_leaf and max_features. Do not invent a measured score.")}]}
    ).encode()
    url = catalog_url if args.catalog else api_url
    request = urllib.request.Request(url, data=body, headers=headers)
    result = {"url": url, "model": None if args.catalog else args.model,
              "session_id": session, "credentials_in_report": False}
    started = time.monotonic()
    try:
        proxy = urllib.request.ProxyHandler() if args.use_env_proxy else urllib.request.ProxyHandler({})
        opener = urllib.request.build_opener(proxy, NoRedirect())
        with opener.open(request, timeout=60) as response:
            raw = response.read(4 * 1024 * 1024 + 1)
            if len(raw) > 4 * 1024 * 1024:
                raise ValueError("Response exceeds probe size limit")
            result["http_status"] = response.status
            payload = json.loads(raw)
            if args.catalog:
                result["catalog"] = payload
            else:
                result["response"] = {k: payload[k] for k in (
                    "id", "model", "type", "role", "stop_reason", "usage") if k in payload}
                result["response"]["content"] = [x for x in payload.get("content", []) if x.get("type") == "text"]
            result["status"] = "ok"
    except urllib.error.HTTPError as exc:
        result.update(status="http_error", http_status=exc.code,
                      error=exc.read(8192).decode("utf-8", errors="replace"))
        exc.close()
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
    result["wall_seconds"] = round(time.monotonic() - started, 3)
    encoded = json.dumps(result, ensure_ascii=False, indent=2)
    if key:
        encoded = encoded.replace(key, "[REDACTED]")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(encoded)
    public = json.loads(encoded)
    if args.catalog and "catalog" in public:
        catalog = public.pop("catalog")
        public["catalog_type"] = type(catalog).__name__
        if isinstance(catalog, dict):
            public["catalog_keys"] = list(catalog)
            items = catalog.get("data", [])
            public["models"] = [x.get("id") for x in items if isinstance(x, dict)]
    print(json.dumps(public, ensure_ascii=False))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
