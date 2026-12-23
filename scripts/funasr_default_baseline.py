"""FunASR 默认 diarization baseline on the 8-dataset evaluation set.

This script does NOT use this repository's VAD/split/cluster/bridge pipeline.
It runs FunASR's own AutoModel pipeline (ASR + FSMN-VAD + punc + CAM++ spk_model)
and evaluates the returned sentence_info speaker labels with the same 10ms DER
definitions used by the pipeline.

The model directories are local copies; no custom vad_kwargs / clustering thresholds
are passed. Defaults recorded in the output JSON.

Example:
    python scripts/funasr_default_baseline.py \
        --gt-dir "path/to/ground_truth" \
        --models-root "path/to/models" \
        --out out/funasr_baseline
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf


sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import Segment, metrics, read_textgrid  # noqa: E402

DATASETS = [
    "R8001_M8004", "R8003_M8001", "R8007_M8010", "R8007_M8011",
    "R8008_M8013", "R8009_M8018", "R8009_M8019", "R8009_M8020",
]

DEFAULT_MODELS = {
    "asr": "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
    "vad": "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
    "punc": "iic/punc_ct-transformer_cn-en-common-vocab471067-large",
    "spk": "iic/speech_campplus_sv_zh-cn_16k-common",
}


def build_model(models_root: Path, device: str, ncpu: int):
    from funasr import AutoModel
    import funasr

    paths = {k: str(models_root / v) for k, v in DEFAULT_MODELS.items()}
    model = AutoModel(
        model=paths["asr"],
        vad_model=paths["vad"],
        punc_model=paths["punc"],
        spk_model=paths["spk"],
        device=device,
        ncpu=ncpu,
        hub="ms",
        disable_update=True,
    )
    config = {
        "funasr_version": getattr(funasr, "__version__", "unknown"),
        "asr_model": paths["asr"],
        "asr_alias": "paraformer-zh -> speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch (FunASR name_maps)",
        "vad_model": paths["vad"],
        "punc_model": paths["punc"],
        "spk_model": paths["spk"],
        "device": device,
        "ncpu": ncpu,
        "hub": "ms",
        "spk_mode": "punc_segment (FunASR default)",
        "vad_kwargs": "{} (FunASR default)",
        "generate_kwargs": {"batch_size_s": 300, "return_spk_res": "FunASR default(True)"},
        "notes": "No POC energy VAD/chunking/clustering/bridge; no custom post-processing. "
                 "sentence_info spk labels are taken as returned by FunASR. "
                 "paraformer-zh alias maps to the SeacoParaformer model in FunASR 1.4.15.",
    }
    return model, config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--models-root", required=True)
    ap.add_argument("--out", default="out/funasr_baseline")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ncpu", type=int, default=4)
    ap.add_argument("--no-mono", action="store_true",
                    help="do not write downmixed mono wavs; pass original wav to FunASR")
    args = ap.parse_args()

    gt_dir, out_dir = Path(args.gt_dir), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    mono_dir = out_dir / "mono"
    mono_dir.mkdir(exist_ok=True)

    t_load = time.time()
    model, config = build_model(Path(args.models_root), args.device, args.ncpu)
    config["model_load_seconds"] = round(time.time() - t_load, 1)

    rows = []
    for ds in args.datasets.split(","):
        ds = ds.strip()
        if not ds:
            continue
        matches = list(gt_dir.glob(f"{ds}_MS*.wav"))
        if not matches:
            raise FileNotFoundError(f"{ds}: no wav")
        wav_path = matches[0]
        mono = wav_path if args.no_mono else mono_dir / f"{ds}.wav"
        if not args.no_mono:
            wav, sr = sf.read(wav_path, dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            sf.write(mono, wav, sr, subtype="PCM_16")

        t0 = time.time()
        result = model.generate(input=str(mono))
        r0 = result[0] if result else {}
        sentences = r0.get("sentence_info") or []
        hyp = [
            Segment(float(s["start"]) / 1000.0, float(s["end"]) / 1000.0,
                    f"spk{s.get('spk', 'NA')}")
            for s in sentences
            if s.get("end", 0) > s.get("start", 0)
        ]
        tiers = read_textgrid(gt_dir / f"{ds}.TextGrid")
        m = metrics(hyp, tiers)
        row = {
            "dataset": ds,
            "audio": wav_path.name,
            "n_segments": len(hyp),
            "n_speakers": len({s.speaker for s in hyp}),
            "metrics": m,
            "elapsed_s": round(time.time() - t0, 1),
        }
        rows.append(row)
        print(f"{ds}: n_seg={len(hyp)} n_spk={row['n_speakers']} "
              f"der={m.get('standard_der')} oa={m.get('overlap_aware_der')} "
              f"coverage={m.get('coverage')} t={row['elapsed_s']}s", flush=True)
        (out_dir / "funasr_default_8datasets.json").write_text(
            json.dumps({"config": config, "rows": rows}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print("wrote", out_dir / "funasr_default_8datasets.json")


if __name__ == "__main__":
    main()