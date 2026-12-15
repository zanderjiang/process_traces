"""Any OpenAI-compatible /chat/completions endpoint: vLLM, SGLang, LiteLLM proxy, or a hosted API.

Config keys:
  base_url      e.g. http://localhost:8000/v1 (a port-forward or in-cluster service for our own vLLM)
  model         served model name
  api_key_env   name of an environment variable holding the key; omit for none. Keys never go in the config.
  structured    json_schema (vLLM/SGLang guided decoding, OpenAI structured outputs) | json_object | none
  temperature, max_tokens, timeout, retries
  extra_body    merged into the request, e.g. {chat_template_kwargs = {enable_thinking = false}} for Qwen3
  external      default: false for localhost / private addresses / *.svc*, true otherwise
"""
from __future__ import annotations

import ipaddress
import json
import os
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse

from ..schema import extract_json
from .base import Backend, JudgeRequest, JudgeResult, register


def _is_private(url: str) -> bool:
    host = urlparse(url).hostname or ""
    if host in ("localhost",) or host.endswith(".local") or ".svc" in host or host.endswith(".internal"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback
    except ValueError:
        return False


@register("openai")
class OpenAICompat(Backend):
    mode = "prompt"

    @property
    def external(self) -> bool:
        if "external" in self.cfg:
            return bool(self.cfg["external"])
        return not _is_private(self.cfg["base_url"])

    def _post(self, body: dict) -> dict:
        url = self.cfg["base_url"].rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.cfg.get("api_key_env"):
            key = os.environ.get(self.cfg["api_key_env"])
            if not key:
                raise RuntimeError(f"environment variable {self.cfg['api_key_env']} is not set")
            headers["Authorization"] = f"Bearer {key}"
        data = json.dumps(body).encode()
        tries = int(self.cfg.get("retries", 3))
        for i in range(tries):
            try:
                req = urllib.request.Request(url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=float(self.cfg.get("timeout", 600))) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                msg = e.read()[:500].decode(errors="replace")
                if e.code in (429, 500, 502, 503, 504) and i < tries - 1:
                    time.sleep(2 ** i * 5)
                    continue
                raise RuntimeError(f"HTTP {e.code}: {msg}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if i < tries - 1:
                    time.sleep(2 ** i * 5)
                    continue
                raise

    def _judge(self, req: JudgeRequest) -> JudgeResult:
        body = {"model": self.cfg["model"],
                "messages": [{"role": "system", "content": req.system}, {"role": "user", "content": req.user_prompt()}],
                "temperature": float(self.cfg.get("temperature", 0.0)),
                "max_tokens": int(self.cfg.get("max_tokens", 2048))}
        st = self.cfg.get("structured", "json_schema")
        if st == "json_schema":
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "verdict", "schema": req.schema, "strict": True}}
        elif st == "json_object":
            body["response_format"] = {"type": "json_object"}
        body.update(self.cfg.get("extra_body") or {})
        r = self._post(body)
        msg = r["choices"][0]["message"]
        text = msg.get("content") or ""
        u = r.get("usage") or {}
        usage = {"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens"),
                 "cached_input_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens")}
        return JudgeResult(extract_json(text), raw=text[:4000], usage=usage)
