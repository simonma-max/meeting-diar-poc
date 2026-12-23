"""10ms frame DER + TextGrid reader used by the FunASR baseline and pipeline evaluator.

The metric definitions follow the original project's
evaluation/scripts/ab_compare/core/der.py:
- standard DER: one reference speaker per frame (first tier in TextGrid order);
- overlap-aware DER: on overlap frames, any matching GT speaker counts as correct;
- denominator: GT speaker-frames.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Segment:
    start: float
    end: float
    speaker: str


def read_textgrid(path: Path) -> dict[str, list[tuple[float, float]]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    tiers: dict[str, list[tuple[float, float]]] = {}
    for block in re.split(r"(?=^\s*item \[\d+\]:\s*$)", text, flags=re.M)[1:]:
        if "IntervalTier" not in block:
            continue
        m = re.search(r'name = "([^"]+)"', block)
        if not m:
            continue
        ivs = [
            (float(a), float(b))
            for a, b in re.findall(
                r"intervals \[\d+\]:\s*xmin = ([\d.]+)\s*xmax = ([\d.]+)", block)
        ]
        tiers[m.group(1)] = ivs
    return tiers


def _frame_start(t: float, frame_ms: int) -> int:
    return max(0, int(t * 1000 / frame_ms))


def _frame_end(t: float, frame_ms: int, n: int) -> int:
    return min(n, int(math.ceil(t * 1000 / frame_ms)))


def metrics(hyp: list[Segment], tiers: dict[str, list[tuple[float, float]]],
            frame_ms: int = 10) -> dict:
    max_end = max((b for ivs in tiers.values() for _, b in ivs), default=0.0)
    if max_end == 0:
        return {}
    n = int(math.ceil(max_end * 1000 / frame_ms))

    ref_single: list[str | None] = [None] * n
    for name, ivs in tiers.items():
        for a, b in ivs:
            for fi in range(_frame_start(a, frame_ms), _frame_end(b, frame_ms, n)):
                if ref_single[fi] is None:
                    ref_single[fi] = name

    ref_multi: list[set[str]] = [set() for _ in range(n)]
    for name, ivs in tiers.items():
        for a, b in ivs:
            for fi in range(_frame_start(a, frame_ms), _frame_end(b, frame_ms, n)):
                ref_multi[fi].add(name)

    hyp_frames: list[str | None] = [None] * n
    for s in sorted(hyp, key=lambda s: s.start):
        for fi in range(_frame_start(s.start, frame_ms), _frame_end(s.end, frame_ms, n)):
            hyp_frames[fi] = s.speaker

    hyp_speakers = sorted({h for h in hyp_frames if h is not None})
    ref_speakers = sorted({r for r in ref_single if r is not None})

    def greedy_match(multi: bool) -> dict[str, str]:
        matching: dict[str, str] = {}
        used: set[str] = set()
        for hs in hyp_speakers:
            best, best_cnt = None, 0
            for rs in ref_speakers:
                if rs in used:
                    continue
                if multi:
                    cnt = sum(1 for fi in range(n)
                              if hyp_frames[fi] == hs and rs in ref_multi[fi])
                else:
                    cnt = sum(1 for fi in range(n)
                              if hyp_frames[fi] == hs and ref_single[fi] == rs)
                if cnt > best_cnt:
                    best, best_cnt = rs, cnt
            if best is not None and best_cnt > 0:
                matching[hs] = best
                used.add(best)
        return matching

    matching = greedy_match(False)
    speech_frames = sum(1 for r in ref_single if r is not None)
    fa = miss = conf = 0
    for fi in range(n):
        r, h = ref_single[fi], hyp_frames[fi]
        if r is None and h is None:
            continue
        if r is None:
            fa += 1
        elif h is None:
            miss += 1
        elif not (h in matching and matching[h] == r):
            conf += 1

    matching_oa = greedy_match(True)
    oa_fa = oa_miss = oa_conf = 0
    speaker_frames = 0
    for fi in range(n):
        rset, h = ref_multi[fi], hyp_frames[fi]
        if not rset:
            if h is not None:
                oa_fa += 1
            continue
        speaker_frames += len(rset)
        if h is None:
            oa_miss += len(rset)
        elif not (h in matching_oa and matching_oa[h] in rset):
            oa_conf += len(rset)

    covered = sum(1 for fi in range(n)
                  if ref_single[fi] is not None and hyp_frames[fi] is not None)
    return {
        "standard_der": round((fa + miss + conf) / speech_frames * 100, 2) if speech_frames else 0.0,
        "standard_miss": round(miss / speech_frames * 100, 2) if speech_frames else 0.0,
        "standard_conf": round(conf / speech_frames * 100, 2) if speech_frames else 0.0,
        "standard_fa": round(fa / speech_frames * 100, 2) if speech_frames else 0.0,
        "overlap_aware_der": round((oa_fa + oa_miss + oa_conf) / speaker_frames * 100, 2)
        if speaker_frames else 0.0,
        "coverage": round(covered / speech_frames * 100, 2) if speech_frames else 0.0,
        "n_ref_speakers": len(ref_speakers),
        "n_hyp_speakers": len(hyp_speakers),
        "speech_frames": speech_frames,
        "speaker_frames": speaker_frames,
    }
