# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Generate six-domain predictions from a SAMTok-v2 model and optionally decode mask tokens."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "third_parts/sam2"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("STUDENT_MODEL"),
                        help="Hugging Face repo id (e.g. MSALabPKU/SAMTok-v2-4B) or local checkpoint dir")
    parser.add_argument("--input", type=Path, required=True, help="JSONL with id, data_source, prompt/messages, images")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-root", default=os.environ.get("MOPD_IMAGE_ROOT"))
    parser.add_argument("--image-mode", choices=["files", "keys"], default="files",
                        help="Interpret bare image references as files or TFRecord keys")
    parser.add_argument("--codec", default=os.environ.get("SAMTOK_CODEC"),
                        help="Tokenizer HF repo id (e.g. MSALabPKU/SAMTok-v2-Tokenizer) or local checkpoint dir")
    parser.add_argument("--sam2-checkpoint", default=os.environ.get("SAM2_CKPT_PATH") or None)
    parser.add_argument("--decode-masks", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-pixels", type=int, default=2097152)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--enable-thinking", action="store_true", help="Non-segmentation domains only")
    args = parser.parse_args()
    if not args.model or (args.decode_masks and not args.codec):
        parser.error("Set --model/STUDENT_MODEL and, for mask decoding, --codec/SAMTOK_CODEC")
    if args.image_root:
        os.environ["MOPD_IMAGE_ROOT"] = args.image_root

    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from datalib.mask_tokens import text_to_codes
    from datalib.mopd import convert_record
    from datalib.mopd_images import open_image
    from modeling.mopd.evaluation import answer_part, encode_mask, grounded_phrases
    from modeling.mopd.prompt_protocol import segmentation_template
    from modeling.mopd.split_prompt import SEG_DOMAINS, convert_messages

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16).to(args.device).eval()
    codec = None
    if args.decode_masks:
        from modeling.tokenizer import RegionTokenizer

        codec = RegionTokenizer.load(args.codec, args.sam2_checkpoint).to(args.device).eval()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Never silently append predictions from a different model to an old run.
    with args.input.open() as inputs, args.output.open("x") as output:
        seen = set()
        for index, line in enumerate(inputs):
            if not line.strip():
                continue
            raw = json.loads(line)
            record = convert_record(
                raw, index=index, image_root=args.image_root, max_pixels=args.max_pixels, image_mode=args.image_mode
            )
            sample_id = str(raw.get("id", index))
            if sample_id in seen:
                raise ValueError(f"Duplicate sample id: {sample_id}")
            seen.add(sample_id)
            images = [open_image(im["image"]) for im in record["images"]]
            is_seg = record["data_source"] in SEG_DOMAINS
            messages = convert_messages(record["prompt"], record["data_source"], "v2") if is_seg else record["prompt"]
            typed, image_index = [], 0
            for message in messages:
                content = []
                for part_index, part in enumerate(message["content"].split("<image>")):
                    if part_index:
                        content.append({"type": "image", "image": images[image_index]})
                        image_index += 1
                    if part:
                        content.append({"type": "text", "text": part})
                typed.append(dict(message, content=content, samtok_seg=is_seg))
            template = processor.chat_template or processor.tokenizer.chat_template
            if is_seg:
                template = segmentation_template(template)
            text = processor.apply_chat_template(
                typed, tokenize=False, add_generation_prompt=True,
                chat_template=template, enable_thinking=args.enable_thinking,
            )
            tensor_inputs = processor(
                text=[text], images=images, return_tensors="pt",
                min_pixels=3136, max_pixels=args.max_pixels,
            ).to(args.device)
            with torch.inference_mode():
                generated = model.generate(**tensor_inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            response = processor.tokenizer.decode(generated[0, tensor_inputs["input_ids"].shape[1]:], skip_special_tokens=False)
            response = response.removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
            prefix = text.rsplit("<|im_start|>assistant", 1)[-1]
            answer = answer_part(response, open_think="<think>" in prefix and "</think>" not in prefix)
            codes = text_to_codes(answer)
            mask_image = images[int(raw.get("mask_image_index", 0))]
            masks = []
            if codec is not None and codes:
                resized = np.array(mask_image.resize((1024, 1024)))
                pixels = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).to(args.device)
                logits = codec.decode(pixels, [torch.tensor(codes, dtype=torch.long, device=args.device)])[0]
                logits = F.interpolate(
                    logits[:, None], size=(mask_image.height, mask_image.width), mode="bilinear", align_corners=False
                )[:, 0]
                masks = [encode_mask(m) for m in (logits > 0).cpu().numpy()]
            prediction = {
                "id": sample_id,
                "data_source": record["data_source"],
                "response": response,
                "answer": answer,
                "codes": codes,
                "masks": masks,
                "masks_decoded": codec is not None,
                "image_size": [mask_image.height, mask_image.width],
                "groundings": grounded_phrases(answer, codes, masks),
            }
            output.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            output.flush()


if __name__ == "__main__":
    main()
