# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Rebase a tfd-utils index built elsewhere onto the local copy of its TFRecord shards.

    python jobs/data/rebase_index.py --index <copy>/all1000.index --tfrecords '<copy>/*.tfrecord' --out <local>.index

Then refer to the set as ``'<copy>/*.tfrecord::<local>.index'``.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from datalib.tfrecords import rebase_index  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", required=True, help="index file to rebase")
    parser.add_argument("--tfrecords", required=True, help="glob of the local shards")
    parser.add_argument("--out", required=True, help="where to write the rebased index")
    args = parser.parse_args()
    n = rebase_index(args.index, args.tfrecords, args.out)
    print(f"{n} keys -> {args.out}")


if __name__ == "__main__":
    main()
