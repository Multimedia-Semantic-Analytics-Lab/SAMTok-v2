# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Score prediction JSONL against annotations; enforce complete ID coverage."""
import argparse
from collections import defaultdict
import importlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def read_index(path):
    records = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        key = str(record["id"])
        if key in records:
            raise ValueError(f"Duplicate id: {key}")
        records[key] = record
    if not records:
        raise ValueError("Empty evaluation input")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scorer", help="Optional benchmark scorer module:function(predictions, references)")
    args = parser.parse_args()
    predictions, references = read_index(args.predictions), read_index(args.references)
    if predictions.keys() != references.keys():
        raise ValueError(f"Evaluation IDs differ: {len(references.keys()-predictions.keys())} missing, "
                         f"{len(predictions.keys()-references.keys())} unexpected")
    for key, ref in references.items():
        if predictions[key]["data_source"] != ref["data_source"]:
            raise ValueError(f"Domain mismatch: {key}")
    if args.scorer:
        module, name = args.scorer.split(":", 1)
        report = getattr(importlib.import_module(module), name)(predictions, references)
    else:
        from modeling.mopd.evaluation import segmentation_score, exact_match, dgc_score
        per_domain = defaultdict(list)
        for key, reference in references.items():
            prediction = predictions[key]
            domain = reference["data_source"]
            if domain in ("res", "gres", "mrrs", "dgc") and not prediction.get("masks_decoded"):
                raise ValueError(f"{key}: run inference with --decode-masks before mask scoring")
            if domain in ("res", "gres", "mrrs"):
                score = segmentation_score(prediction, reference)
            elif domain in ("vqa", "region_caption"):
                score = {"normalized_exact_match": exact_match(prediction["answer"], reference["answers"])}
            elif domain == "dgc":
                score = dgc_score(prediction, reference)
            else:
                raise ValueError(f"Unknown domain: {domain}")
            per_domain[domain].append(dict(score, id=key))
        metrics = {}
        for domain, scores in per_domain.items():
            values = {"n": len(scores)}
            if domain in ("res", "gres", "mrrs"):
                total_union = sum(s["union"] for s in scores)
                values.update(giou=sum(s["iou"] for s in scores) / len(scores),
                              ciou=sum(s["intersection"] for s in scores) / total_union if total_union else 1.0,
                              precision_at_05=sum(s["iou"] >= 0.5 for s in scores) / len(scores))
                empty = [s for s in scores if s["gt_empty"]]
                values["no_object_accuracy"] = sum(s["pred_empty"] for s in empty) / len(empty) if empty else None
            else:
                values.update({k: sum(s[k] for s in scores) / len(scores) for k in scores[0] if k != "id"})
            metrics[domain] = values
        report = {"metrics": metrics, "per_sample": dict(per_domain),
                  "protocol": "offline_union_mask_and_lexical_v1",
                  "note": "DGC uses lexical matching; text uses normalized exact match. "
                          "For official VQA, caption, DGC or multi-round protocols, use --scorer."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report.get("metrics", report), indent=2))


if __name__ == "__main__":
    main()
