# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Run every SAMTok-v2 task on one image; save the answers to results.json and the masks as overlays.

    python jobs/demo/run.py --model MSALabPKU/SAMTok-v2-4B --out demo_out

Region captioning reuses the mask predicted for the RES query, given to the tokenizer as a mask, as its
bounding box, and as its centroid point; results.json also reports how well each of these region tokens
reconstructs that mask (tokenizer IoU). The language models were trained on tokens encoded from masks, so a
box or a point is first decoded into a mask by the tokenizer and that mask is encoded again before captioning.
"""

from __future__ import annotations

import argparse
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modeling.tokenizer import RegionTokenizer, decode_masks, encode_regions, parse_grounded_caption
from modeling.tokenizer.helpers import answer_part

COCO_CATS = "http://images.cocodataset.org/val2017/000000039769.jpg"
DGC_PROMPT = (
    "Describe this image in detail. For each object you mention, output its "
    "segmentation mask inline, right after the phrase that refers to it."
)


def load_image(src: str) -> Image.Image:
    if src.startswith(("http://", "https://")):
        with urllib.request.urlopen(src) as r:
            return Image.open(io.BytesIO(r.read())).convert("RGB")
    return Image.open(src).convert("RGB")


def overlay(image: Image.Image, masks: np.ndarray) -> Image.Image:
    canvas = np.array(image)
    rng = np.random.default_rng(0)
    for m in masks:
        canvas[m] = (0.45 * canvas[m] + 0.55 * rng.integers(0, 256, 3)).astype(np.uint8)
    return Image.fromarray(canvas)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="MSALabPKU/SAMTok-v2-4B")
    parser.add_argument("--codec", default="MSALabPKU/SAMTok-v2-Tokenizer")
    parser.add_argument("--image", default=COCO_CATS, help="local path or URL")
    parser.add_argument("--out", type=Path, default=Path("demo_out"))
    parser.add_argument("--res", default="the cat on the left")
    parser.add_argument("--gres", default="remote controls")
    parser.add_argument("--gres-none", default="the dog")
    parser.add_argument("--mrrs", nargs=2, default=["Segment the cat on the right.", "Now segment the remote control next to it."])
    parser.add_argument("--vqa", default="How many cats are in this image, and what are they doing?")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto").eval()
    processor = AutoProcessor.from_pretrained(args.model)
    codec = RegionTokenizer.load(args.codec).to("cuda").eval()
    image = load_image(args.image)

    def chat(messages, max_new_tokens=1024, **template_kwargs) -> str:
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            **template_kwargs,
        ).to(model.device)
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        text = processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        return text.split("<|im_end|>")[0]

    def ask(question: str, **kwargs) -> str:
        content = [{"type": "image", "image": image}, {"type": "text", "text": question}]
        return chat([{"role": "user", "content": content}], **kwargs)

    results: dict[str, dict] = {}

    def record(name: str, prompt: str, answer: str, masks: np.ndarray | None = None, **extra) -> None:
        entry = {"prompt": prompt, "answer": answer, **extra}
        if masks is not None:
            entry["num_masks"] = int(len(masks))
            overlay(image, masks).save(args.out / f"{name}.png")
        results[name] = entry
        print(f"[{name}] {answer!r}" + (f" -> {len(masks)} mask(s)" if masks is not None else ""), flush=True)

    prompt = f"Segment one COCO instance: {args.res}"
    answer = ask(prompt)
    res_masks = decode_masks(codec, image, answer)
    record("res", prompt, answer, res_masks)

    for name, phrase in (("gres", args.gres), ("gres_none", args.gres_none)):
        prompt = f"Segment all matching COCO instances, or say none: {phrase}"
        answer = ask(prompt)
        record(name, prompt, answer, decode_masks(codec, image, answer))

    first_q, second_q = args.mrrs
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image}, {"type": "text", "text": f"{first_q} Always output a mask."},
    ]}]
    first = chat(messages)
    messages += [
        {"role": "assistant", "content": [{"type": "text", "text": answer_part(first).strip()}]},
        {"role": "user", "content": [{"type": "text", "text": second_q}]},
    ]
    second = chat(messages)
    record("mrrs_turn1", messages[0]["content"][1]["text"], first, decode_masks(codec, image, first))
    record("mrrs_turn2", second_q, second, decode_masks(codec, image, second))

    answer = ask(DGC_PROMPT, enable_thinking=False, max_new_tokens=512)
    caption, phrases = parse_grounded_caption(answer)
    record("dgc", DGC_PROMPT, answer, decode_masks(codec, image, answer), caption=caption, phrases=phrases)

    if len(res_masks):
        target = res_masks[0]
        ys, xs = np.nonzero(target)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        point = [float(xs.mean()), float(ys.mean())]
        for kind, prompt_kwargs in (("mask", {"masks": target[None]}), ("box", {"boxes": [box]}), ("point", {"points": [[point]]})):
            region = encode_regions(codec, image, **prompt_kwargs)[0]
            recon = decode_masks(codec, image, region)[0]
            if kind != "mask":
                region = encode_regions(codec, image, masks=recon[None])[0]
            prompt = f"Describe the region {region} in detail."
            answer = ask(prompt, enable_thinking=False, max_new_tokens=512)
            record(f"regc_{kind}", prompt, answer, recon[None], tokenizer_iou=round(iou(recon, target), 4))

    answer = ask(args.vqa, enable_thinking=False, max_new_tokens=2048)
    record("vqa", args.vqa, answer)

    (args.out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"wrote {args.out / 'results.json'}")


if __name__ == "__main__":
    main()
