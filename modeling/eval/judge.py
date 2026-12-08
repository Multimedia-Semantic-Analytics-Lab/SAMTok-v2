# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible LLM judge client for DGC-Bench and DLC-Bench (Appendix C.3 & C.4).

Configured exclusively via standard environment variables or explicit arguments:
  - ``OPENAI_API_KEY``: bearer token for the OpenAI-compatible chat completions endpoint.
  - ``OPENAI_BASE_URL``: API base URL (default: ``https://api.openai.com/v1``).
  - ``EVAL_JUDGE_MODEL``: default judge model name when not passed on the CLI.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

DEFAULT_BASE_URL = "https://api.openai.com/v1"
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class OpenAICompatibleJudge:
    """Thread-safe OpenAI-compatible chat completions judge with persistent JSON caching."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 4,
        cache_path: str | Path | None = None,
    ):
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        raw_base = base_url if base_url is not None else os.environ.get("OPENAI_BASE_URL")
        self.base_url = (raw_base or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.cache_path = Path(cache_path) if cache_path else None
        self._lock = threading.Lock()
        self._cache: dict[str, Any] = self._load_cache()
        self.stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def _load_cache(self) -> dict[str, Any]:
        if self.cache_path is None or not self.cache_path.is_file():
            return {}
        try:
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def save_cache(self) -> None:
        if self.cache_path is None:
            return
        with self._lock:
            snapshot = dict(self._cache)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        tmp.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.cache_path)

    def chat(self, prompt: str, *, max_tokens: int, temperature: float = 0.0) -> str:
        """Call ``/chat/completions`` with retry/backoff and return stripped assistant text."""
        if not self.api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is required when LLM judge scoring is enabled. "
                "Set OPENAI_API_KEY (and optionally OPENAI_BASE_URL for custom endpoints)."
            )
        url = f"{self.base_url}/chat/completions"
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
            }
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                usage = body.get("usage") or {}
                with self._lock:
                    self.stats["calls"] += 1
                    self.stats["prompt_tokens"] += int(usage.get("prompt_tokens", 0))
                    self.stats["completion_tokens"] += int(usage.get("completion_tokens", 0))
                content = body["choices"][0]["message"]["content"]
                return (content or "").strip()
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"Judge API request failed after {self.max_retries} attempts: {last_err}")

    # --- DGC-Bench prompts (Appendix C.4) ---

    def is_synonym(self, phrase_a: str, phrase_b: str) -> bool:
        """Judge whether two phrases can refer to the same object (cached by normalized pair)."""
        key = f"syn::{phrase_a.lower().strip()} ||| {phrase_b.lower().strip()}"
        with self._lock:
            if key in self._cache:
                return bool(self._cache[key])
        prompt = (
            "Could these two phrases refer to the SAME object in an image? Answer YES if they "
            "name the same thing, OR if one is a more general or more specific term for the "
            'other (hypernym/hyponym, e.g. "skyscraper"/"building", "fire truck"/"vehicle", '
            '"rose bush"/"plant", "boy"/"person"). Answer NO only if they are clearly different '
            'objects, sibling categories (e.g. "car"/"truck"), or one is just a part of the '
            f'other. Reply only YES or NO.\nA: "{phrase_a}"\nB: "{phrase_b}"'
        )
        try:
            out = self.chat(prompt, max_tokens=3, temperature=0.0)
            decision = out.upper().startswith("Y")
        except RuntimeError:
            return False
        with self._lock:
            self._cache[key] = decision
        return decision

    def judge_coverage(self, caption: str, ref_phrases: Sequence[str]) -> set[int]:
        """Return indices of reference phrases mentioned in ``caption``."""
        if not ref_phrases:
            return set()
        listing = "\n".join(f"{i}: {p}" for i, p in enumerate(ref_phrases))
        prompt = (
            f'Caption:\n"{caption}"\n\n'
            "For each numbered phrase below, is that thing mentioned/described in the caption? "
            f"Reply with a JSON list of the indices that ARE mentioned, e.g. [0,2,5].\n{listing}"
        )
        try:
            out = self.chat(prompt, max_tokens=120, temperature=0.0)
        except RuntimeError:
            return set()
        match = re.search(r"\[[\d,\s]*\]", out)
        if not match:
            return set()
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return set()
        return {int(i) for i in parsed if isinstance(i, int) and 0 <= i < len(ref_phrases)}

    def judge_correctness(
        self,
        pred_caption: str,
        ref_caption: str,
        object_categories: Sequence[str],
    ) -> float | None:
        """Return fraction of candidate atomic claims supported by reference info, or ``None``."""
        cats = ", ".join(sorted({c for c in object_categories if c}))[:1500]
        prompt = (
            "You verify a CANDIDATE image caption against REFERENCE ground-truth info about the "
            "same image. Decompose the candidate into atomic factual claims. Count how many are "
            "SUPPORTED vs CONTRADICTED/UNSUPPORTED by the reference. "
            'Reply ONLY as JSON {"supported":N,"total":M}.\n\n'
            f'REFERENCE caption: "{ref_caption}"\n'
            f"REFERENCE objects present: {cats}\n\n"
            f'CANDIDATE: "{pred_caption}"'
        )
        try:
            out = self.chat(prompt, max_tokens=60, temperature=0.0)
        except RuntimeError:
            return None
        match = re.search(r"\{[^}]*\}", out)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
            total = float(data.get("total", 0))
            supported = float(data.get("supported", 0))
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
        if total <= 0:
            return None
        return max(0.0, min(1.0, supported / total))

    # --- REGC / DLC-Bench prompt (Appendix C.3) ---

    def judge_dlc_choice(
        self,
        caption: str,
        question: str,
        choices: Sequence[Sequence[Any]],
        *,
        cache_key: str | None = None,
    ) -> float | None:
        """Select the multiple-choice answer for a DLC-Bench question and return its weight."""
        if cache_key is not None:
            with self._lock:
                if cache_key in self._cache:
                    return self._cache[cache_key]
        if not choices or len(choices) > len(_LETTERS):
            raise ValueError(f"Expected 1..{len(_LETTERS)} choices, got {len(choices)}")
        letters = _LETTERS[: len(choices)]
        opts = "\n".join(f"{letters[i]}. {c[0]}" for i, c in enumerate(choices))
        prompt = (
            "You will be given a generated description of an image region, and a multiple-choice "
            "question about what that description mentions. Pick the single most applicable choice "
            "based ONLY on the description text.\n\n"
            f"Description: {caption}\n\n"
            f"Question: {question}\n"
            f"{opts}\n\n"
            f"Answer with just the letter (A-{letters[-1]})."
        )
        out = self.chat(prompt, max_tokens=4, temperature=0.0).upper()
        weight: float | None = None
        for i, letter in enumerate(letters):
            if out.startswith(letter):
                weight = float(choices[i][1])
                break
        if cache_key is not None:
            with self._lock:
                self._cache[cache_key] = weight
        return weight
