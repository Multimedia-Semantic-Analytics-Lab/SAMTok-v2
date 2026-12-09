# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Convert six-domain JSONL or saved Arrow datasets to prompt-only verl parquet."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from datalib.mopd import TEACHERS, allocate, convert_record


def read_rows(path):
    if path.is_dir():
        from datasets import load_from_disk
        yield from load_from_disk(str(path))
    else:
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True, metavar="DOMAIN=PATH",
                        help="JSONL or saved Arrow Dataset; repeat for each source")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--image-mode", choices=["files", "keys"], default="files",
                        help="Interpret bare image references as files or TFRecord keys")
    parser.add_argument("--rows", type=int, help="Sample without replacement; default keeps all rows")
    parser.add_argument("--domain-ratios", type=int, nargs=6, metavar="WEIGHT",
                        help="RES GRES MRRS caption VQA DGC (paper region-focused mix: 15 24 30 16 6 9; "
                             "uniform-task ablation: 15 20 15 15 20 15; default follows source counts)")
    parser.add_argument("--min-pixels", type=int, default=4096,
                        help="Per-image minimum pixel budget (4096 = 4 visual tokens on Qwen3.5 32px stride)")
    parser.add_argument("--max-pixels", type=int, default=2097152,
                        help="Per-image maximum pixel budget (2097152 = 2,048 visual tokens on Qwen3.5 32px stride)")
    parser.add_argument("--smoke-per-domain", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (
        (args.rows is not None and args.rows <= 0)
        or args.smoke_per_domain < 1
        or args.min_pixels < 1024
        or args.max_pixels < args.min_pixels
    ):
        parser.error("rows and smoke-per-domain must be positive; require 1024 <= min-pixels <= max-pixels")
    if args.domain_ratios is not None and args.rows is None:
        parser.error("--domain-ratios requires --rows")
    pools = defaultdict(list)
    seen = set()
    for source in args.source:
        domain, sep, filename = source.partition("=")
        if not sep or domain not in TEACHERS:
            parser.error("--source must be DOMAIN=PATH with a supported domain")
        identity = (domain, str(Path(filename).resolve()))
        if identity in seen:
            parser.error("The same source was supplied twice")
        seen.add(identity)
        for row in read_rows(Path(filename)):
            if row.get("data_source", domain) != domain:
                raise ValueError("Record data_source differs from --source domain")
            converted = convert_record(dict(row, data_source=domain), index=len(pools[domain]),
                                       image_root=args.image_root, min_pixels=args.min_pixels,
                                       max_pixels=args.max_pixels, image_mode=args.image_mode)
            pools[domain].append(converted)
    rng = random.Random(args.seed)
    counts = [len(pools[d]) for d in TEACHERS]
    requested = allocate(args.rows, args.domain_ratios or counts) if args.rows else counts
    rows, smoke = [], []
    for domain, count in zip(TEACHERS, requested):
        if count > len(pools[domain]):
            raise ValueError(f"{domain}: requested {count}, only {len(pools[domain])} available")
        chosen = rng.sample(pools[domain], count)
        rows.extend(chosen)
        smoke.extend(chosen[:args.smoke_per_domain])
    if not rows:
        raise ValueError("No training rows")
    import pandas as pd
    args.out.mkdir(parents=True, exist_ok=True)
    for output, name in ((rows, "train"), (smoke, "smoke")):
        rng.shuffle(output)
        records = [dict(r, extra_info=dict(r["extra_info"], index=i)) for i, r in enumerate(output)]
        pd.DataFrame(records).to_parquet(args.out / f"{name}.parquet", index=False)
    manifest = {"rows": len(rows), "smoke_rows": len(smoke), "seed": args.seed,
                "domain_counts": dict(Counter(r["data_source"] for r in rows)),
                "teacher_counts": dict(Counter(r["teacher_key"] for r in rows)),
                "domain_ratios": args.domain_ratios}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
