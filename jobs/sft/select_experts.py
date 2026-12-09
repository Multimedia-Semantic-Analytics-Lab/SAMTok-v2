# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Select routed experts for ESFT from routing profiles written by ``modeling/swift/esft_mcore.py``.

Two selection modes:
  * ``dgc_specific`` (paper default for Qwen3.5-35B-A3B, 468 experts): experts whose combined DGC text+mask
    routing share is >= ``--ratio`` (default 4.0) times their VQA routing share and above uniform ``1/E``,
    unioned with the mask-token top-``p`` prefix (default ``p=0.2``).
  * ``esft`` (standard cumulative-share ESFT, e.g. 1,179 experts at ``p=0.2``): smallest prefix of experts
    per ``(tag, class, layer)`` whose cumulative share >= ``p``, unioned over requested tags and classes.

    python jobs/sft/select_experts.py <profile_dir> --mode dgc_specific \\
        --dgc-tags sa1b,coco --vqa-tags honey --ratio 4.0 --p 0.2 --out esft_profile.json
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np


def load_profile(path: str) -> dict:
    z = np.load(path)
    return {
        "cnt": z["cnt"],
        "gate": z["gate"],
        "calls": z["calls"],
        "tokens": z["tokens"],
        "meta": json.loads(str(z["meta"])),
    }


def prefix_sets(mat: np.ndarray, p: float) -> tuple[list[list[int]], list[tuple[int, float, float]]]:
    """``mat [L, E]`` -> per-layer sorted expert-id prefix reaching cumulative share >= ``p``."""
    n_layers, n_exp = mat.shape
    out, diag = [], []
    for layer in range(n_layers):
        v = mat[layer].astype(np.float64)
        tot = v.sum()
        if tot <= 0:
            out.append([])
            diag.append((0, 0.0, 0.0))
            continue
        r = v / tot
        order = np.argsort(-r)
        cum = np.cumsum(r[order])
        k = min(int(np.searchsorted(cum, p, side="left")) + 1, n_exp)
        out.append(sorted(int(i) for i in order[:k]))
        top25 = float(r[order[: max(1, n_exp // 4)]].sum())
        h = -(r[r > 0] * np.log(r[r > 0])).sum()
        diag.append((k, top25, float(np.exp(h))))
    return out, diag


def select_esft(
    profiles: dict[str, dict],
    tags: list[str],
    classes: list[str],
    p: float = 0.2,
    score: str = "token",
) -> dict:
    first = next(iter(profiles.values()))["meta"]
    cls_idx = {n: i for i, n in enumerate(first["classes"])}
    n_layers, n_exp = int(first["n_layers"]), int(first["n_exp"])
    union = [set() for _ in range(n_layers)]
    key = "cnt" if score == "token" else "gate"
    for tag in tags:
        for cls in classes:
            mat = profiles[tag][key][cls_idx[cls]]
            if mat.sum() == 0:
                continue
            sets, _ = prefix_sets(mat, p)
            for layer in range(n_layers):
                union[layer] |= set(sets[layer])
    sizes = [len(s) for s in union]
    return {
        "score": score,
        "p": p,
        "tags": tags,
        "classes": classes,
        "n_layers": n_layers,
        "n_exp": n_exp,
        "layers": {str(l): sorted(union[l]) for l in range(n_layers)},
        "sizes": sizes,
    }


def select_dgc_specific(
    profiles: dict[str, dict],
    dgc_tags: list[str],
    vqa_tags: list[str],
    ratio: float = 4.0,
    p: float = 0.2,
    score: str = "token",
) -> dict:
    """Select DGC-enriched experts (share >= ratio * VQA share and > 1/E) union mask-token p-prefix."""
    first = next(iter(profiles.values()))["meta"]
    cls_idx = {n: i for i, n in enumerate(first["classes"])}
    n_layers, n_exp = int(first["n_layers"]), int(first["n_exp"])
    key = "cnt" if score == "token" else "gate"

    dgc_tm = sum(
        profiles[t][key][cls_idx["text"]].astype(np.float64) + profiles[t][key][cls_idx["mask"]].astype(np.float64)
        for t in dgc_tags
    )
    dgc_mask = sum(profiles[t][key][cls_idx["mask"]].astype(np.float64) for t in dgc_tags)
    vqa_all = sum(
        profiles[t][key][cls_idx["text"]].astype(np.float64) + profiles[t][key][cls_idx["image"]].astype(np.float64)
        for t in vqa_tags
    )

    mask_sets, _ = prefix_sets(dgc_mask, p)
    layers_out: dict[str, list[int]] = {}
    vqa_masses: list[float] = []
    for layer in range(n_layers):
        r_dgc = dgc_tm[layer] / max(dgc_tm[layer].sum(), 1e-12)
        r_vqa = vqa_all[layer] / max(vqa_all[layer].sum(), 1e-12)
        enriched = {
            int(e) for e in range(n_exp) if r_dgc[e] > (1.0 / n_exp) and r_dgc[e] >= ratio * r_vqa[e]
        }
        sel = sorted(enriched | set(mask_sets[layer]))
        layers_out[str(layer)] = sel
        vqa_masses.append(float(r_vqa[sel].sum()) if sel else 0.0)
    sizes = [len(layers_out[str(l)]) for l in range(n_layers)]
    return {
        "score": f"dgc-specific: (dgc text+mask share >= {ratio:g}x vqa share, > 1/E) UNION mask-token p={p:g}",
        "p": f"r{ratio:g}+mask{p:g}",
        "tags": dgc_tags + vqa_tags,
        "classes": ["text", "mask"],
        "n_layers": n_layers,
        "n_exp": n_exp,
        "layers": layers_out,
        "sizes": sizes,
        "vqa_mass_mean": float(np.mean(vqa_masses)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile_dir", help="directory of <tag>.npz routing profiles")
    ap.add_argument("--mode", choices=["dgc_specific", "esft"], default="dgc_specific")
    ap.add_argument("--p", type=float, default=0.2)
    ap.add_argument("--ratio", type=float, default=4.0, help="DGC/VQA routing-share ratio (dgc_specific mode)")
    ap.add_argument("--score", choices=["token", "gate"], default="token")
    ap.add_argument("--classes", default="text,image,mask", help="classes to union (esft mode)")
    ap.add_argument("--tags", default="", help="comma-separated tags (esft mode; default all .npz files)")
    ap.add_argument("--dgc-tags", default="sa1b,coco", help="DGC tags (dgc_specific mode)")
    ap.add_argument("--vqa-tags", default="honey", help="VQA tags (dgc_specific mode)")
    ap.add_argument("--out", default="", help="output JSON path")
    args = ap.parse_args()

    files = sorted(
        f for f in os.listdir(args.profile_dir) if f.endswith(".npz") and ".partial" not in f and ".atexit" not in f
    )
    all_tags = [f[:-4] for f in files]
    profiles = {t: load_profile(os.path.join(args.profile_dir, t + ".npz")) for t in all_tags}

    if args.mode == "dgc_specific":
        dgc_tags = [t.strip() for t in args.dgc_tags.split(",") if t.strip()]
        vqa_tags = [t.strip() for t in args.vqa_tags.split(",") if t.strip()]
        result = select_dgc_specific(profiles, dgc_tags, vqa_tags, ratio=args.ratio, p=args.p, score=args.score)
    else:
        tags = [t.strip() for t in args.tags.split(",") if t.strip()] if args.tags else all_tags
        classes = [c.strip() for c in args.classes.split(",") if c.strip()]
        result = select_esft(profiles, tags, classes, p=args.p, score=args.score)

    sizes = result["sizes"]
    n_exp = result["n_exp"]
    print(
        f"selected {sum(sizes)} experts across {len(sizes)} layers "
        f"(mean {np.mean(sizes):.1f}/{n_exp} = {np.mean(sizes) / n_exp * 100:.1f}%, "
        f"range [{min(sizes)}-{max(sizes)}])"
    )
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
