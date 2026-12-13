"""Host-only OpenAI-compatible chat, with optional Vertex service-account authentication."""
import base64
import http.client
import json
import os
import random
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from .common import ROOT, LabError


def encoded(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def post(url, data, headers, timeout, opener=None):
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    open_fn = opener.open if opener is not None else urllib.request.urlopen
    with open_fn(req, timeout=timeout) as response:
        return json.load(response)


class Model:
    def __init__(self):
        local = ROOT / "lab.local.json"
        config = json.loads(local.read_text()) if local.exists() else {}
        self.key = os.environ.get("SERPULO_LLM_API_KEY", config.get("api_key", ""))
        credential = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", config.get("credentials_file", ""))
        self.sa = None
        if not self.key:
            if not credential:
                raise LabError("Set GOOGLE_APPLICATION_CREDENTIALS or SERPULO_LLM_API_KEY on the host")
            with open(credential) as f:
                self.sa = json.load(f)
        endpoint = config.get("endpoint")
        if self.sa and not endpoint:
            endpoint = ("https://aiplatform.googleapis.com/v1/projects/" + self.sa["project_id"]
                        + "/locations/global/endpoints/openapi/chat/completions")
        self.endpoint = os.environ.get("SERPULO_LLM_ENDPOINT", endpoint or "")
        self.model = os.environ.get("SERPULO_LLM_MODEL", config.get("model", ""))
        if not self.endpoint or not self.model:
            raise LabError("Configure SERPULO_LLM_ENDPOINT and SERPULO_LLM_MODEL for your provider")
        self.proxy = (os.environ.get("SERPULO_LLM_PROXY") or config.get("proxy")
                      or os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
                      or os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy") or "")
        self.opener = (urllib.request.build_opener(urllib.request.ProxyHandler({"http": self.proxy, "https": self.proxy}))
                       if self.proxy else None)
        self.token = None
        self.expiry = 0
        self.calls = self.input_tokens = self.output_tokens = 0
        self.native_tools = True
        self._lock = threading.Lock()

    def bearer(self, timeout):
        if self.key:
            return self.key
        with self._lock:
            now = int(time.time())
            if self.token and now < self.expiry - 90:
                return self.token
            addr = self.sa.get("token_uri", "https://oauth2.googleapis.com/token")
            header = {"alg": "RS256", "typ": "JWT", "kid": self.sa["private_key_id"]}
            claims = {"iss": self.sa["client_email"], "scope": "https://www.googleapis.com/auth/cloud-platform",
                      "aud": addr, "iat": now, "exp": now + 3600}
            raw = ".".join(encoded(json.dumps(x).encode()) for x in (header, claims))
            with tempfile.NamedTemporaryFile() as f:
                f.write(self.sa["private_key"].encode())
                f.flush()
                sig = subprocess.run(["openssl", "dgst", "-sha256", "-sign", f.name],
                                     input=raw.encode(), capture_output=True, check=True, timeout=5).stdout
            data = urllib.parse.urlencode({"grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                                           "assertion": raw + "." + encoded(sig)}).encode()
            token = post(addr, data, {"Content-Type": "application/x-www-form-urlencoded"}, timeout, self.opener)
            self.token, self.expiry = token["access_token"], now + token["expires_in"]
            return self.token

    def completion(self, messages, max_tokens=8192, timeout=180, tools=None, temperature=0.35,
                   reasoning_effort=None):
        deadline = time.monotonic() + timeout
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens}
        if reasoning_effort:
            if reasoning_effort not in ("none", "low", "high", "max"):
                raise ValueError("unsupported reasoning effort")
            payload["reasoning_effort"] = reasoning_effort
        else:
            payload["temperature"] = temperature
        with self._lock:
            use_tools = bool(tools and self.native_tools)
        if use_tools:
            payload["tools"] = tools
        last = "timeout"
        max_attempts = 10
        empty_replies = 0
        for attempt in range(max_attempts):
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                token = self.bearer(min(remaining, 20))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                result = post(self.endpoint, json.dumps(payload, ensure_ascii=False).encode(),
                              {"Content-Type": "application/json", "Authorization": "Bearer " + token},
                              min(remaining, 120), self.opener)
                message = result["choices"][0]["message"]
                usage = result.get("usage") or {}
                with self._lock:
                    self.calls += 1
                    self.input_tokens += usage.get("prompt_tokens", 0)
                    self.output_tokens += usage.get("completion_tokens", 0)
                if (message.get("content") or "").strip() or message.get("tool_calls"):
                    return message
                empty_replies += 1
                if empty_replies >= 3:
                    return message
                last = "empty model response"
            except urllib.error.HTTPError as exc:
                last = f"provider HTTP {exc.code}"
                if exc.code in (400, 422) and "tools" in payload:
                    with self._lock:
                        self.native_tools = False
                    del payload["tools"]
                elif exc.code == 401 and self.sa:
                    with self._lock:
                        self.token = None
                elif exc.code not in (408, 429, 500, 502, 503, 504):
                    raise LabError(last) from exc
            except urllib.error.URLError as exc:
                cause = type(exc.reason).__name__ if isinstance(exc.reason, BaseException) else ""
                last = f"model connection failed (URLError: {cause})" if cause else "model connection failed (URLError)"
            except (TimeoutError, http.client.HTTPException,
                    ValueError, KeyError, IndexError, OSError) as exc:
                last = f"model connection failed ({type(exc).__name__})"
            if attempt + 1 < max_attempts:
                remaining = deadline - time.monotonic()
                if remaining <= 1.0:
                    break
                time.sleep(min(min(25, 2**attempt) + random.random(), remaining - 0.5))
        raise LabError(last)

    def chat(self, messages, max_tokens=3500, timeout=100, **options):
        return self.completion(messages, max_tokens, timeout, **options).get("content") or ""
