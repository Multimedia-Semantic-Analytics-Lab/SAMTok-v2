# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Fail-fast preflight for (M)OPD launches. Run BEFORE burning a GPU allocation.

Asserts, in order:
  1. every model dir exists and has config.json + tokenizer files
  2. student/teacher TOKENIZER IDENTITY: full vocab dicts are equal (not just sizes).
     --shared-vqa-vocab permits an exact VQA subset only with runtime token guards.
     MOPD is token-id-level: the teacher forwards over the STUDENT's rollout token
     ids (verl rewrites prompt_length := prompt+response, response_length := 1).
     If any id maps to a different string on the teacher side, the k1 loss is
     computed on garbage and training still LOOKS healthy — so this is an
     assertion, never a comment.
  3. mask-token round trip: '<|mt_start|><|mt_0000|>..<|mt_4095|><|mt_end|>' style
     strings encode to single ids on the student and decode back to the identical
     string on every teacher.
     The guarded original VQA teacher is exempt from mask-token round trips.
  4. train parquet: routing keys (data_source) match the launcher's teacher keys
     (single-teacher pools accept anything by verl's _resolve_teacher_key),
     extra_info.source identifies a supported MOPD domain, image files exist,
     prompts contain the <image> placeholder.

Usage (from the launcher):
  python -m modeling.mopd.preflight --student <dir> --teacher seg=<dir> [--teacher k=<dir> ...] \
      --train-file <parquet> [--single-teacher]
Exit code 0 = safe to launch.
"""

import argparse
import json
import os
import sys

from datalib.mopd import TEACHERS
VISION_CONFIG_KEYS = (
    "patch_size",
    "temporal_patch_size",
    "merge_size",
    "min_pixels",
    "max_pixels",
    "image_mean",
    "image_std",
    "size",
    "do_resize",
    "do_rescale",
    "rescale_factor",
    "do_normalize",
)


def die(msg: str):
    print(f"[preflight][FAIL] {msg}", flush=True)
    sys.exit(1)


def ok(msg: str):
    print(f"[preflight][ok] {msg}", flush=True)


def check_model_dir(name: str, path: str):
    if not os.path.isdir(path):
        die(f"{name}: model dir does not exist: {path}")
    for f in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        if not os.path.isfile(os.path.join(path, f)):
            die(f"{name}: missing {f} in {path}")
    with open(os.path.join(path, "config.json")) as fh:
        cfg = json.load(fh)
    if os.path.isfile(os.path.join(path, "adapter_config.json")):
        die(f"{name}: {path} contains adapter_config.json — expected a MERGED full model")
    ok(f"{name}: dir + config.json present ({path})")
    return cfg


def load_tokenizer(path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, trust_remote_code=True)


def vision_signature(path: str):
    # Transformers saves equivalent processors in different file layouts.
    from transformers import AutoProcessor
    cfg = AutoProcessor.from_pretrained(path, local_files_only=os.path.isdir(path)).image_processor.to_dict()
    return {k: cfg[k] for k in (*VISION_CONFIG_KEYS, 'resample', 'do_convert_rgb') if k in cfg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher", action="append", default=[],
                    help="routing_key=model_dir (repeatable)")
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--single-teacher", action="store_true",
                    help="exactly one teacher configured -> routing key match not required")
    ap.add_argument("--teacher-key", default="data_source",
                    help="parquet column used for teacher routing")
    ap.add_argument("--skip-image-check", action="store_true",
                    help="skip full parquet image path scan for large training files")
    ap.add_argument("--shared-vqa-vocab", action="store_true",
                    help="allow exact VQA vocabulary subset only with the guarded agent loop")
    args = ap.parse_args()

    teachers = {}
    for t in args.teacher:
        if "=" not in t:
            die(f"--teacher must be routing_key=dir, got: {t}")
        k, p = t.split("=", 1)
        if k in teachers:
            die(f"duplicate teacher routing key: {k}")
        teachers[k] = p
    if not teachers:
        die("no --teacher given")
    if args.single_teacher and len(teachers) != 1:
        die(f"--single-teacher but {len(teachers)} teachers given")

    # 1. model dirs
    student_cfg = check_model_dir("student", args.student)
    teacher_cfgs = {k: check_model_dir(f"teacher[{k}]", p) for k, p in teachers.items()}

    # 2. tokenizer identity (full vocab, not just size)
    stok = load_tokenizer(args.student)
    svocab = stok.get_vocab()
    ok(f"student tokenizer: vocab={len(svocab)}")
    for k, p in teachers.items():
        ttok = load_tokenizer(p)
        tvocab = ttok.get_vocab()
        st_vs = student_cfg.get("vocab_size") or student_cfg.get("text_config", {}).get("vocab_size")
        tt_vs = teacher_cfgs[k].get("vocab_size") or teacher_cfgs[k].get("text_config", {}).get("vocab_size")
        if args.shared_vqa_vocab and k == 'vqa':
            from modeling.mopd.shared_vocab import shared_vocab_limit
            try:
                limit = shared_vocab_limit(svocab, tvocab, tt_vs)
            except ValueError as exc:
                die(str(exc))
            if os.environ.get('SAMTOK_MOPD_VQA_SHARED_VOCAB_SIZE') != str(limit):
                die('Shared VQA limit does not match the configured tokenizer')
            if os.environ.get('VERL_TEACHER_PROMPT_ADAPTER') != 'modeling.mopd.vqa_shared_vocab':
                die('Shared VQA requires the teacher token-ID guard')
            agent_path = os.environ.get('SAMTOK_MOPD_AGENT_LOOP_CONFIG', '')
            import yaml
            if not os.path.isfile(agent_path):
                die('Shared VQA requires the guarded agent loop configuration')
            with open(agent_path) as fh:
                loops = yaml.safe_load(fh)
            expected = [{'name': 'single_turn_agent', '_target_':
                         'modeling.mopd.vqa_shared_vocab.SharedVocabSingleTurnAgentLoop'}]
            if loops != expected:
                die('Unexpected shared VQA agent loop configuration')
            ok(f'teacher[vqa]: exact shared IDs [0, {limit}); padded rows excluded; guards configured')
            continue
        if tvocab != svocab:
            only_s = {t for t in svocab if t not in tvocab or tvocab[t] != svocab[t]}
            die(f"teacher[{k}]: tokenizer vocab differs from student "
                f"({len(only_s)} tokens mismatch, e.g. {sorted(only_s)[:5]}) — "
                f"token-level distillation would be computed on garbage")
        if st_vs != tt_vs:
            die(f"teacher[{k}]: config vocab_size {tt_vs} != student {st_vs}")
        ok(f"teacher[{k}]: tokenizer identical to student (vocab={len(tvocab)}, cfg vocab_size={tt_vs})")

        # 3. mask-token round trip on this teacher
        probe = "<|mt_start|><|mt_0000|><|mt_2047|><|mt_2048|><|mt_4095|><|mt_end|>"
        sids = stok.encode(probe, add_special_tokens=False)
        if len(sids) != 6:
            die(f"student: mask-token probe encodes to {len(sids)} ids (expected 6 single-token ids): {sids}")
        rt = ttok.decode(sids)
        if rt != probe:
            die(f"teacher[{k}]: mask-token round trip broken: student ids {sids} decode to {rt!r}")
        ok(f"teacher[{k}]: mask-token round trip exact ({len(sids)} ids)")

    # 3b. vision processor identity for image-token accounting.
    student_vision_sig = vision_signature(args.student)
    for k, p in teachers.items():
        teacher_vision_sig = vision_signature(p)
        if teacher_vision_sig != student_vision_sig:
            die(
                f"teacher[{k}]: vision processor signature differs from student; "
                f"student={student_vision_sig}, teacher={teacher_vision_sig}"
            )
        ok(f"teacher[{k}]: vision processor signature matches student")

    # 4. train parquet
    if not os.path.isfile(args.train_file):
        die(f"train parquet missing: {args.train_file}")
    import pandas as pd

    df = pd.read_parquet(args.train_file)
    if len(df) == 0:
        die("train parquet is empty")
    if args.teacher_key not in df:
        die(f"teacher routing column missing: {args.teacher_key}")
    ds_vals = set(df[args.teacher_key].unique().tolist())
    if not args.single_teacher and len(teachers) > 1:
        unmatched = ds_vals - set(teachers)
        if unmatched:
            die(f"{args.teacher_key} values with no teacher: {sorted(unmatched)} "
                f"(teachers: {sorted(teachers)}) — verl raises at routing time")
    ok(f"parquet: {len(df)} rows, {args.teacher_key}={sorted(ds_vals)}")

    srcs = {r.get("source") for r in df["extra_info"]}
    bad = srcs - set(TEACHERS)
    if bad:
        die(f"Unsupported MOPD domains: {sorted(bad)}")
    for row in df.to_dict("records"):
        domain = row["data_source"]
        if domain not in TEACHERS or row[args.teacher_key] != TEACHERS[domain]:
            die(f"Incorrect teacher routing for domain {domain}")
    ok(f"MOPD domains and routing: {sorted(srcs)}")

    if args.skip_image_check:
        ok("image path/byte scan skipped")
    else:
        n_missing = 0
        n_bad_bytes = 0
        for imgs in df["images"]:
            for e in imgs:
                if not isinstance(e, dict):
                    continue
                if "bytes" in e:
                    if not e["bytes"]:
                        n_bad_bytes += 1
                    continue
                p = e.get("image")
                if isinstance(p, str) and p.startswith(("samtok-key://", "samtok-file://")):
                    from datalib.mopd_images import open_image
                    try:
                        open_image(p).load()
                    except (OSError, ValueError, KeyError) as exc:
                        die(f"Cannot load image {p}: {exc}")
                    continue
                if p and not os.path.isfile(p):
                    n_missing += 1
        if n_missing:
            die(f"{n_missing} image paths in parquet do not exist on disk")
        if n_bad_bytes:
            die(f"{n_bad_bytes} image byte entries are empty")
        ok("all image path/byte entries are valid")

    n_noimg = sum(1 for pr, imgs in zip(df["prompt"], df["images"])
                  if sum(m["content"].count("<image>") for m in pr) != len(imgs))
    if n_noimg:
        die(f"{n_noimg} prompts have an incorrect number of <image> placeholders")
    ok("all prompts carry <image>")

    print("[preflight] ALL CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
