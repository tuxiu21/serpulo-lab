"""Host-only OpenAI-compatible chat, with optional Vertex service-account authentication."""
import base64
import json
import os
import random
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

from .common import ROOT, LabError


def encoded(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def post(url, data, headers, timeout):
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


class Model:
    def __init__(self):
        local = ROOT / "lab.local.json"
        config = json.loads(local.read_text()) if local.exists() else {}
        self.key = os.environ.get("SERPULO_LLM_API_KEY", "")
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
        self.token = None
        self.expiry = 0
        self.calls = self.input_tokens = self.output_tokens = 0
        self.native_tools = True

    def bearer(self, timeout):
        if self.key:
            return self.key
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
        token = post(addr, data, {"Content-Type": "application/x-www-form-urlencoded"}, timeout)
        self.token, self.expiry = token["access_token"], now + token["expires_in"]
        return self.token

    def completion(self, messages, max_tokens=3500, timeout=100, tools=None):
        deadline = time.monotonic() + timeout
        payload = {"model": self.model, "messages": messages, "temperature": 0.35, "max_tokens": max_tokens}
        if tools and self.native_tools:
            payload["tools"] = tools
        last = "timeout"
        for attempt in range(4):
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                token = self.bearer(min(remaining, 15))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                result = post(self.endpoint, json.dumps(payload, ensure_ascii=False).encode(),
                              {"Content-Type": "application/json", "Authorization": "Bearer " + token},
                              min(remaining, 60))
                usage = result.get("usage") or {}
                self.calls += 1
                self.input_tokens += usage.get("prompt_tokens", 0)
                self.output_tokens += usage.get("completion_tokens", 0)
                return result["choices"][0]["message"]
            except urllib.error.HTTPError as exc:
                last = f"provider HTTP {exc.code}"
                if exc.code in (400, 422) and "tools" in payload:
                    self.native_tools = False
                    del payload["tools"]
                elif exc.code == 401 and self.sa:
                    self.token = None
                elif exc.code not in (408, 429, 500, 502, 503, 504):
                    raise LabError(last) from exc
            except (TimeoutError, urllib.error.URLError) as exc:
                last = f"model connection failed ({type(exc).__name__})"
            time.sleep(max(0, min(2**attempt + random.random(), deadline - time.monotonic())))
        raise LabError(last)

    def chat(self, messages, max_tokens=3500, timeout=100):
        return self.completion(messages, max_tokens, timeout).get("content") or ""
