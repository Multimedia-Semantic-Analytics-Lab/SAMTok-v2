# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Training board: run metrics are collected into SQLite and rendered as one self-contained HTML page.

    python jobs/board/board.py serve --db board.sqlite --out <html dir> --runs '<runs root>/*' --interval 120
    python jobs/board/board.py import-csv --db board.sqlite --run reference/<name> --csv curve.csv

* ``collect`` reads every run directory matched by ``--runs``: ``metrics.jsonl`` and ``eval.jsonl`` (tokenizer
  training and its evaluation) and ``tensorboard/`` event files (SFT); values are upserted per
  (run, step, metric), so re-collecting is safe.
* ``import-csv`` adds a reference curve (columns ``step`` plus one column per metric), e.g. a published run,
  to compare new runs against.
* ``render`` writes ``index.html``: a table of runs and one chart per metric, all runs of that metric overlaid.
* ``serve`` repeats collect + render every ``--interval`` seconds.

Only the Python standard library is needed, plus ``tensorboard`` to read SFT event files.
"""

from __future__ import annotations

import argparse
import csv
import glob
import html
import json
import os
import sqlite3
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (name TEXT PRIMARY KEY, kind TEXT, path TEXT, updated REAL);
CREATE TABLE IF NOT EXISTS metrics (run TEXT, step INTEGER, key TEXT, value REAL, PRIMARY KEY (run, step, key));
"""
# Metrics shown first, in this order; any other metric follows alphabetically.
PREFERRED = ["loss", "lm loss", "iou_m", "iou_b", "iou_p", "iou_mb", "iou_mp", "loss_mask", "loss_quant", "grad_norm",
             "grad-norm", "lr", "learning-rate", "codebook_use", "sec_per_step", "throughput"]


def connect(path: str) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    return db


def _upsert(db, run: str, kind: str, path: str, rows: list[tuple[int, str, float]]) -> None:
    db.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?)", (run, kind, path, time.time()))
    db.executemany("INSERT OR REPLACE INTO metrics VALUES (?, ?, ?, ?)", [(run, s, k, v) for s, k, v in rows])


def _jsonl_rows(path: str) -> list[tuple[int, str, float]]:
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:  # a line being written
                continue
            rows += [(int(rec["step"]), k, float(v)) for k, v in rec.items()
                     if k not in ("step", "time", "epoch") and isinstance(v, (int, float))]
    return rows


def _tensorboard_rows(logdir: str) -> list[tuple[int, str, float]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(logdir, size_guidance={"scalars": 0})
    acc.Reload()
    return [(e.step, tag, float(e.value)) for tag in acc.Tags()["scalars"] for e in acc.Scalars(tag)]


def collect(db, patterns: list[str]) -> int:
    n = 0
    for pattern in patterns:
        for run_dir in sorted(glob.glob(pattern)):
            name = os.path.basename(os.path.normpath(run_dir))
            jsonl = [os.path.join(run_dir, f) for f in ("metrics.jsonl", "eval.jsonl") if os.path.isfile(os.path.join(run_dir, f))]
            if jsonl:
                _upsert(db, name, "tokenizer", run_dir, [row for path in jsonl for row in _jsonl_rows(path)])
                n += 1
            elif glob.glob(os.path.join(run_dir, "tensorboard", "events.*")):
                _upsert(db, name, "sft", run_dir, _tensorboard_rows(os.path.join(run_dir, "tensorboard")))
                n += 1
    db.commit()
    return n


def import_csv(db, run: str, path: str, kind: str = "reference") -> None:
    rows = []
    with open(path) as f:
        for rec in csv.DictReader(f):
            step = int(float(rec.pop("step")))
            rows += [(step, k, float(v)) for k, v in rec.items() if v not in ("", None)]
    _upsert(db, run, kind, path, rows)
    db.commit()


PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#4b5563"]


def _chart(title: str, series: dict[str, list[tuple[int, float]]], colors: dict[str, str]) -> str:
    w, h, pad = 560, 260, 44
    points = [p for s in series.values() for p in s]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    x0, x1 = min(xs), max(xs) or 1
    y0, y1 = min(ys), max(ys)
    if y1 == y0:
        y1 = y0 + 1
    sx = lambda x: pad + (x - x0) / ((x1 - x0) or 1) * (w - 2 * pad)  # noqa: E731
    sy = lambda y: h - pad + (y0 - y) / (y1 - y0) * (h - 2 * pad)  # noqa: E731
    lines = []
    for run, pts in series.items():
        d = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        lines.append(f'<polyline fill="none" stroke="{colors[run]}" stroke-width="1.5" points="{d}"><title>{html.escape(run)}</title></polyline>')
    ticks = []
    for i in range(5):
        y = y0 + (y1 - y0) * i / 4
        ticks.append(f'<text x="{pad - 6}" y="{sy(y) + 4:.1f}" text-anchor="end">{y:.4g}</text>'
                     f'<line x1="{pad}" x2="{w - pad}" y1="{sy(y):.1f}" y2="{sy(y):.1f}" class="grid"/>')
    ticks.append(f'<text x="{pad}" y="{h - pad + 16}">{x0}</text><text x="{w - pad}" y="{h - pad + 16}" text-anchor="end">{x1}</text>')
    return (f'<figure><figcaption>{html.escape(title)}</figcaption>'
            f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}">{"".join(ticks)}{"".join(lines)}</svg></figure>')


def render(db, out_dir: str, title: str = "SAMTok-v2 training") -> str:
    runs = db.execute("SELECT name, kind, path, updated FROM runs ORDER BY kind, name").fetchall()
    colors = {r[0]: PALETTE[i % len(PALETTE)] for i, r in enumerate(runs)}
    rows = []
    for name, kind, path, updated in runs:
        last = db.execute("SELECT MAX(step) FROM metrics WHERE run = ?", (name,)).fetchone()[0]
        loss = db.execute(
            "SELECT value FROM metrics WHERE run = ? AND key IN ('loss', 'lm loss') ORDER BY step DESC LIMIT 1", (name,)
        ).fetchone()
        rows.append(
            f'<tr><td><span class="dot" style="background:{colors[name]}"></span>{html.escape(name)}</td><td>{kind}</td>'
            f'<td class="num">{last if last is not None else ""}</td><td class="num">{f"{loss[0]:.4f}" if loss else ""}</td>'
            f'<td>{time.strftime("%Y-%m-%d %H:%M", time.localtime(updated))}</td><td class="path">{html.escape(path)}</td></tr>'
        )
    keys = [k for (k,) in db.execute("SELECT DISTINCT key FROM metrics")]
    keys.sort(key=lambda k: (PREFERRED.index(k) if k in PREFERRED else len(PREFERRED), k))
    charts = []
    for key in keys:
        series = {}
        for (name,) in db.execute("SELECT DISTINCT run FROM metrics WHERE key = ? ORDER BY run", (key,)):
            pts = db.execute("SELECT step, value FROM metrics WHERE run = ? AND key = ? ORDER BY step", (name, key)).fetchall()
            series[name] = pts
        charts.append(_chart(key, series, colors))
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><style>
:root {{ --bg:#ffffff; --fg:#1f2937; --muted:#6b7280; --line:#e5e7eb; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#111827; --fg:#e5e7eb; --muted:#9ca3af; --line:#374151; }} }}
body {{ background:var(--bg); color:var(--fg); font:14px/1.4 system-ui, sans-serif; margin:0 auto; padding:16px; max-width:1240px; }}
table {{ border-collapse:collapse; width:100%; margin-bottom:24px; }} td, th {{ border-bottom:1px solid var(--line); padding:6px 8px; text-align:left; }}
.num {{ text-align:right; font-variant-numeric:tabular-nums; }} .path {{ color:var(--muted); font-size:12px; word-break:break-all; }}
.dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; }}
.grid-wrap {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(min(100%, 560px), 1fr)); gap:16px; }}
figure {{ margin:0; }} figcaption {{ font-weight:600; margin-bottom:4px; }} svg {{ width:100%; height:auto; }}
svg text {{ fill:var(--muted); font-size:11px; }} svg .grid {{ stroke:var(--line); }}
.wrap {{ overflow-x:auto; }}
</style></head><body><h1>{html.escape(title)}</h1><p style="color:var(--muted)">Updated {time.strftime("%Y-%m-%d %H:%M:%S")}</p>
<div class="wrap"><table><tr><th>Run</th><th>Kind</th><th class="num">Last step</th><th class="num">Last loss</th><th>Updated</th><th>Path</th></tr>
{"".join(rows)}</table></div><div class="grid-wrap">{"".join(charts)}</div></body></html>"""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "index.html")
    with open(path + ".tmp", "w") as f:
        f.write(page)
    os.replace(path + ".tmp", path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("collect", "render", "serve"):
        p = sub.add_parser(name)
        p.add_argument("--db", required=True)
        p.add_argument("--runs", action="append", default=[], help="glob of run directories (repeatable)")
        p.add_argument("--out", default=None, help="directory for index.html")
        p.add_argument("--title", default="SAMTok-v2 training")
        p.add_argument("--interval", type=int, default=120)
    p = sub.add_parser("import-csv")
    p.add_argument("--db", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--csv", required=True)
    args = parser.parse_args()

    db = connect(args.db)
    if args.cmd == "import-csv":
        import_csv(db, args.run, args.csv)
        return
    while True:
        if args.cmd in ("collect", "serve"):
            n = collect(db, args.runs)
            print(f"{time.strftime('%H:%M:%S')} collected {n} runs", flush=True)
        if args.cmd in ("render", "serve") and args.out:
            print(f"{time.strftime('%H:%M:%S')} rendered {render(db, args.out, args.title)}", flush=True)
        if args.cmd != "serve":
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
