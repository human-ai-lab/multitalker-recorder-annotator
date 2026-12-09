"""ASR first draft for pilot mode: writes PILOT/<id>/draft.json so annotators correct text instead of typing it.

    .venv/bin/python -m tools.asr_draft recordings/<session> --pilot PILOT --pilot-id P1 [--model large-v3] [--language ja]

Needs (run these first): `python -m tools.align` (aligned/<device>.wav) and `python -m corpus vad ... -o PILOT/P1/vad.json`.
Each speaker's turns (their VAD segments joined across gaps up to 1 s, the protocol's rule) are cut from that speaker's
own close-talk track and transcribed with faster-whisper. The draft is the pilot's CER baseline, so it is written once,
before any human edit, and this tool refuses to overwrite an existing draft.json (delete it yourself if you must redo it,
and only before the first annotator has opened the page).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from tools.common import load_session
from tools.pilot import device_map, merge_turns, write_atomic

SR = 16000
PAD_S = 0.2     # context around a turn: Whisper drops the first/last word of tightly cut clips


# Whisper invents video-outro phrases on short or crosstalk-only clips ("ご視聴ありがとうございました" was 30% of the first
# pilot draft). Such text is dropped (the turn stays, empty, and the dropped text is kept under "asr_dropped").
OUTRO = re.compile(r"視聴|チャンネル登録|字幕|高評価")
OUTRO_SHORT = re.compile(r"ありがとうございました|それではまた|次回予告|またね|おやすみなさい|ばいばい")
MAX_CPS = 14.0          # characters per second; Japanese speech is about 5-9, so more is a hallucination on a clip too short for it


def hallucinated(text: str, dur: float) -> bool:
    t = re.sub(r"[、。,.!?！？…\s]", "", text)
    if not t:
        return False
    return bool(OUTRO.search(t)) or len(t) / max(dur, 0.1) > MAX_CPS or (dur < 1.5 and bool(OUTRO_SHORT.search(t)))


def load_16k(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return soxr.resample(x, sr, SR) if sr != SR else x


def transcribe_turn(model, audio: np.ndarray, language: str | None, beam: int) -> str:
    segs, _ = model.transcribe(audio, language=language, beam_size=beam, vad_filter=False,
                               condition_on_previous_text=False, no_speech_threshold=0.6)
    keep = [s.text.strip() for s in segs if s.no_speech_prob < 0.8 or s.avg_logprob > -1.0]
    return " ".join(t for t in keep if t).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path, help="recording folder (session.json + aligned/)")
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--pilot-id", required=True)
    ap.add_argument("--model", default="large-v3", help="tiny/base/small/medium/large-v3 or a CTranslate2 model path")
    ap.add_argument("--language", default="ja", help="'' to detect per turn (use for the code-switching session)")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--device", default="auto", help="auto, cpu or cuda")
    ap.add_argument("--compute-type", default="auto", help="e.g. int8 on CPU, float16 on GPU")
    a = ap.parse_args()

    sdir = a.pilot / a.pilot_id
    out = sdir / "draft.json"
    if out.exists():
        sys.exit(f"{out} already exists: the draft is made once, before any edit, and never overwritten.")
    vad_path = sdir / "vad.json"
    if not vad_path.exists():
        sys.exit(f"{vad_path} not found: run `python -m corpus vad session.json -o {vad_path}` first.")
    vad = json.loads(vad_path.read_text(encoding="utf-8"))
    meta = load_session(a.session)
    dev = device_map(meta)

    turns = merge_turns(vad["segments"])
    unknown = sorted({t["speaker_id"] for t in turns} - set(dev))
    if unknown:
        sys.exit(f"Speakers {unknown} in vad.json have no device in {a.session}/session.json.")
    tracks = {}
    for spk in sorted({t["speaker_id"] for t in turns}):
        wav = a.session / "aligned" / f"{dev[spk]}.wav"
        if not wav.exists():
            sys.exit(f"{wav} not found: run `python -m tools.align {a.session}` first.")
        tracks[spk] = load_16k(wav)

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit("faster-whisper is not installed: uv pip install -p .venv faster-whisper")
    print(f"Loading whisper '{a.model}' (the first run downloads it)…")
    model = WhisperModel(a.model, device=a.device, compute_type=a.compute_type)

    segs = []
    for i, t in enumerate(sorted(turns, key=lambda t: (t["start"], t["speaker_id"])), 1):
        x = tracks[t["speaker_id"]]
        lo, hi = max(0, int((t["start"] - PAD_S) * SR)), min(len(x), int((t["end"] + PAD_S) * SR))
        text = transcribe_turn(model, x[lo:hi], a.language or None, a.beam) if hi - lo > SR * 0.1 else ""
        seg = {"speaker_id": t["speaker_id"], "start": t["start"], "end": t["end"], "text": text}
        if hallucinated(text, t["end"] - t["start"]):
            seg["text"], seg["asr_dropped"] = "", text
            text = f"[dropped: {text}]"
        segs.append(seg)
        print(f"[{i}/{len(turns)}] {t['speaker_id']} {t['start']:.1f}-{t['end']:.1f}{' (flagged)' if t['flag'] else ''}: {text}")

    doc = {"session_id": vad.get("session_id", a.pilot_id), "asr": {"engine": "faster-whisper", "model": a.model,
           "language": a.language or "auto", "beam_size": a.beam}, "segments": segs}
    write_atomic(out, json.dumps(doc, ensure_ascii=False, indent=1))
    empty, dropped = sum(not s["text"] for s in segs), sum("asr_dropped" in s for s in segs)
    print(f"Wrote {out}: {len(segs)} turns ({empty} with no text, {dropped} of them dropped as likely hallucinations). Now start the page with --pilot {a.pilot} --pilot-id {a.pilot_id}.")


if __name__ == "__main__":
    main()
