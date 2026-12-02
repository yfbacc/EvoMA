"""Frozen Qwen judge with content-addressed caching of validated responses."""

import base64
import hashlib
import json
import os
import sqlite3
from pathlib import Path

MODEL = "qwen3.7-plus"
ENDPOINT = "https://dashscope.aliyuncs.com/compatible-mode/v1"


class Judge:
    def __init__(self, cache):
        from openai import OpenAI

        self.client = OpenAI(api_key=os.environ["DASHSCOPE_API_KEY"], base_url=ENDPOINT, timeout=120)
        self.db = sqlite3.connect(cache, timeout=60)
        self.db.execute("CREATE TABLE IF NOT EXISTS scores (signature TEXT PRIMARY KEY, result TEXT)")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.db.close()
        self.client.close()

    def ask(self, system, text, images, accepted, locate=False):
        content = [{"type": "text", "text": text}]
        signature = [MODEL, ENDPOINT, 0, False, 2048, system, text]
        for label, path in images:
            payload = Path(path).read_bytes()
            if not payload.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError(f"Expected a full-frame PNG: {path}")
            signature.append([label, hashlib.sha256(payload).hexdigest()])
            url = "data:image/png;base64," + base64.b64encode(payload).decode("ascii")
            content.extend([{"type": "text", "text": label}, {"type": "image_url", "image_url": {"url": url}}])
        key = hashlib.sha256(json.dumps(signature, ensure_ascii=False).encode()).hexdigest()
        cached = self.db.execute("SELECT result FROM scores WHERE signature = ?", (key,)).fetchone()
        if cached:
            return json.loads(cached[0])
        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
            temperature=0, max_completion_tokens=2048, response_format={"type": "json_object"},
            extra_body={"enable_thinking": False},
        )
        choice = response.choices[0]
        if choice.finish_reason != "stop":
            raise RuntimeError(f"Incomplete judge response ({choice.finish_reason})")
        result = json.loads(choice.message.content)
        if result.get("verdict") not in accepted or not isinstance(result.get("reason"), str):
            raise ValueError("Unexpected judge verdict or missing rationale")
        if locate and not isinstance(result.get("location"), str):
            raise ValueError("Judge response lacks the target location")
        self.db.execute("INSERT OR IGNORE INTO scores VALUES (?, ?)", (key, json.dumps(result)))
        self.db.commit()
        return result
