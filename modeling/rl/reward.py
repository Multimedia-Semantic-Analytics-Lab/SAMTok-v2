# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""verl reward for SAMTok-v2 RES / GRES / MRRS Dr. GRPO.

Loaded by path (``reward.custom_reward_function.path=modeling/rl/reward.py``, ``name=compute_score``).
Mask decoding runs in the companion codec server (``python -m modeling.rl.codec_server``), which caches
results per ``(uid, codes)`` so identical answers within a rollout group decode once.

Row ``kind = extra_info["kind"]`` (``"res"`` default | ``"gres"`` | ``"mr"``), ``extra_info["no_target"]`` for GRES:
  * RES / MRRS: ``0.5 * 1[IoU >= 0.5] + 0.5 * IoU`` minus ``SAMTOK_FORMAT_PENALTY`` (default 0.2) unless the
    response contains exactly one ``<|mt_start|>...<|mt_end|>`` object token group. Set
    ``SAMTOK_RES_REWARD=iou`` for pure IoU.
  * Positive-target GRES: IoU between the union of all predicted masks and the union of all reference masks
    (or ``0.5 * 1[IoU >= 0.5] + 0.5 * IoU`` when ``SAMTOK_GRES_REWARD=step_iou``).
  * No-target GRES: ``1.0`` iff the answer is exactly ``"There is no such object in the image."`` and decodes
    to zero masks; ``0.0`` otherwise (no partial credit, no format penalty).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import urllib.request

NO_TARGET_ANSWER = "There is no such object in the image."
_END_TOKENS = ("<|im_end|>", "<|endoftext|>")


def _codec_url() -> str:
    return os.environ.get("SAMTOK_CODEC_URL", "http://127.0.0.1:18777/score")


def _format_penalty() -> float:
    return float(os.environ.get("SAMTOK_FORMAT_PENALTY", "0.2"))


def _res_mode() -> str:
    mode = os.environ.get("SAMTOK_RES_REWARD", "step_iou")
    if mode not in ("step_iou", "iou"):
        raise ValueError(f"SAMTOK_RES_REWARD must be 'step_iou' or 'iou', got {mode!r}")
    return mode


def _gres_mode() -> str:
    mode = os.environ.get("SAMTOK_GRES_REWARD", "iou")
    if mode not in ("iou", "step_iou"):
        raise ValueError(f"SAMTOK_GRES_REWARD must be 'iou' or 'step_iou', got {mode!r}")
    return mode


def _reward_think() -> bool:
    return os.environ.get("SAMTOK_REWARD_THINK", "0") == "1"


def _post(uid: str, text: str, url: str | None = None) -> dict:
    endpoint = url or _codec_url()
    body = json.dumps({"items": [{"uid": uid, "text": text}]}).encode()
    req = urllib.request.Request(endpoint, data=body, headers={"Content-Type": "application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                return json.loads(resp.read())["results"][0]
        except Exception:  # noqa: BLE001
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def answer_text(text: str, *, think: bool = False) -> str:
    """Strip end tokens and any preceding closed ``<think>...</think>`` block.

    When ``think=True`` (adaptive-thinking rollouts), an unclosed thinking block has no valid answer
    and returns ``""``, matching ``modeling.rl.codec_server.answer_body``.
    """
    for end in _END_TOKENS:
        text = text.split(end, 1)[0]
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1].strip()
    if think:
        return ""
    return text.strip()


def think_used(text: str) -> float:
    """Return 1.0 iff the rollout emitted non-empty reasoning before ``</think>`` (or unclosed reasoning)."""
    for end in _END_TOKENS:
        text = text.split(end, 1)[0]
    if "</think>" not in text:
        stripped = text.replace("<think>", "").strip()
        return float(bool(stripped) and not stripped.startswith("<|mt_start|>") and not stripped.startswith(NO_TARGET_ANSWER))
    return float(bool(text.split("</think>", 1)[0].replace("<think>", "").strip()))


def score_from(
    kind: str,
    no_target: bool,
    result: dict,
    text: str,
    *,
    res_mode: str | None = None,
    gres_mode: str | None = None,
    format_penalty: float | None = None,
    think: bool | None = None,
) -> dict[str, float]:
    """Pure CPU-testable scorer: codec-server result + row metadata -> flat reward dict."""
    iou = float(result["iou"])
    n_blocks = int(result.get("n_blocks", 0))
    penalty = _format_penalty() if format_penalty is None else float(format_penalty)
    r_mode = _res_mode() if res_mode is None else res_mode
    g_mode = _gres_mode() if gres_mode is None else gres_mode
    use_think = _reward_think() if think is None else bool(think)

    out: dict[str, float] = {
        "iou": iou,
        "hit": float(iou >= 0.5),
        "format_ok": 1.0,
        "is_res": 0.0,
        "is_gres_t": 0.0,
        "is_gres_nt": 0.0,
        "is_mr": 0.0,
        "think_used": think_used(text),
        "pred_empty": float(bool(result.get("pred_empty", result.get("area_pred", 0) == 0))),
        "area_ratio": (result["area_pred"] / result["area_gt"]) if result.get("area_gt") else 0.0,
    }
    if kind == "gres":
        if no_target:
            exact = answer_text(text, think=use_think) == NO_TARGET_ANSWER
            ok = exact and bool(result.get("pred_empty")) and n_blocks == 0
            out.update(score=1.0 if ok else 0.0, is_gres_nt=1.0, format_ok=float(exact), hit=float(ok))
        else:
            score = iou if g_mode == "iou" else 0.5 * float(iou >= 0.5) + 0.5 * iou
            out.update(score=score, is_gres_t=1.0)
        return out

    fmt_ok = n_blocks == 1
    base = iou if r_mode == "iou" else 0.5 * float(iou >= 0.5) + 0.5 * iou
    out.update(
        score=base - (0.0 if fmt_ok else penalty),
        format_ok=float(fmt_ok),
        **({"is_mr": 1.0} if kind == "mr" else {"is_res": 1.0}),
    )
    return out


async def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    ei = extra_info or {}
    uid = ei.get("uid") or ground_truth
    result = await asyncio.to_thread(_post, uid, solution_str)
    out = score_from(ei.get("kind", "res"), bool(ei.get("no_target", False)), result, solution_str)
    log_path = os.environ.get("SAMTOK_REWARD_LOG", "")
    if log_path:
        rec = {
            "step": ei.get("step"),
            "uid": uid,
            "kind": ei.get("kind", "res"),
            "nt": bool(ei.get("no_target", False)),
            "hard": bool(ei.get("hard", False)),
            "wrong": bool(ei.get("wrong", False)),
            **{k: round(float(v), 5) for k, v in out.items()},
        }
        try:
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError:
            pass
    return out
