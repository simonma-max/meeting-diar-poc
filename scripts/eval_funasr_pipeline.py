"""Evaluate full-pipeline FunASR runs against the same 8-dataset ground truth.

Reads each run directory produced by main.py (config with moss.provider=funasr):
- 03_moss_raw: FunASR raw segments per chunk (stage 5 only)
- 08_final/final_transcript.json: after my merge/embedding/cluster/bridge/final stages

Outputs raw-chunk DER and final DER per dataset plus averages.
Run with the meeting venv / project env, e.g.:

    python scripts/eval_funasr_pipeline.py \
        --runs-root "outputs/funasr_raw_2026-12-23" \
        --gt-dir "path/to/ground_truth" \
        --raw-baseline "docs/funasr-default-8datasets.json" \
        --out "docs/funasr-pipeline-8datasets.json"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from metrics import Segment, metrics, read_textgrid  # noqa: E402

DATASETS = [
    "R8001_M8004", "R8003_M8001", "R8007_M8010", "R8007_M8011",
    "R8008_M8013", "R8009_M8018", "R8009_M8019", "R8009_M8020",
]


def find_run(runs_root: Path, ds: str) -> Path | None:
    dirs = sorted(runs_root.glob(f"{ds}_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return next((d for d in dirs if (d / "08_final" / "final_transcript.json").exists()), None)


def raw_chunk_segments(run: Path) -> list[Segment]:
    segs: list[Segment] = []
    rawdir = run / "03_moss_raw"
    for p in sorted(rawdir.glob("chunk_*_moss_raw.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        cid = d["chunk_id"]
        cs = float(d.get("chunk_start", 0.0))
        for s in d.get("raw_output", {}).get("segments", []):
            st = cs + float(s["start"])
            en = cs + float(s["end"])
            if en > st:
                segs.append(Segment(st, en, f"C{cid}_{s.get('local_speaker', 'NA')}"))
    return segs


def final_segments(run: Path) -> list[Segment]:
    data = json.loads((run / "08_final" / "final_transcript.json").read_text(encoding="utf-8"))
    segs: list[Segment] = []
    for s in data.get("segments", []):
        sp = s.get("global_speaker") or s.get("speaker") or "UNKNOWN"
        st, en = float(s["start"]), float(s["end"])
        if en > st:
            segs.append(Segment(st, en, str(sp)))
    return segs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--raw-baseline", default=None,
                    help="docs/funasr-default-8datasets.json from the raw baseline run")
    ap.add_argument("--out", default="docs/funasr-pipeline-8datasets.json")
    args = ap.parse_args()

    runs_root, gt_dir = Path(args.runs_root), Path(args.gt_dir)
    full = {}
    if args.raw_baseline:
        raw = json.loads(Path(args.raw_baseline).read_text(encoding="utf-8"))
        full = {r["dataset"]: r for r in raw.get("rows", [])}

    rows = []
    for ds in DATASETS:
        run = find_run(runs_root, ds)
        if run is None:
            print(f"MISSING {ds}")
            continue
        tiers = read_textgrid(gt_dir / f"{ds}.TextGrid")
        a = metrics(raw_chunk_segments(run), tiers)
        b = metrics(final_segments(run), tiers)
        fullm = full.get(ds, {}).get("metrics", {})
        row = {
            "dataset": ds,
            "run_dir": str(run),
            "funasr_raw_full": {
                "standard_der": fullm.get("standard_der"),
                "overlap_aware_der": fullm.get("overlap_aware_der"),
                "coverage": fullm.get("coverage"),
                "n_speakers": fullm.get("n_hyp_speakers"),
            },
            "funasr_raw_chunks": {
                "standard_der": a["standard_der"],
                "overlap_aware_der": a["overlap_aware_der"],
                "coverage": a["coverage"],
                "n_speakers": a["n_hyp_speakers"],
            },
            "funasr_chunks_plus_program": {
                "standard_der": b["standard_der"],
                "overlap_aware_der": b["overlap_aware_der"],
                "coverage": b["coverage"],
                "n_speakers": b["n_hyp_speakers"],
            },
        }
        rows.append(row)
        print(f"{ds}: chunks {a['standard_der']}/{a['overlap_aware_der']} -> "
              f"program {b['standard_der']}/{b['overlap_aware_der']}", flush=True)

    summary = {}
    if rows:
        for key in ("funasr_raw_chunks", "funasr_chunks_plus_program"):
            summary[key] = {
                "mean_standard_der": round(sum(r[key]["standard_der"] for r in rows) / len(rows), 2),
                "mean_overlap_aware_der": round(sum(r[key]["overlap_aware_der"] for r in rows) / len(rows), 2),
                "mean_coverage": round(sum(r[key]["coverage"] for r in rows) / len(rows), 2),
            }
    out = {"rows": rows, "summary": summary}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
