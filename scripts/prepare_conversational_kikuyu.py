#!/usr/bin/env python3
"""Prepare pure-Kikuyu conversational speech + 12 Hz discrete codes for Qwen3-TTS v2.

Designed for real Kenyan Kikuyu podcasts/interviews (e.g., Jeff Kuria / Jeshi na Mathako)
that naturally mix Kikuyu with English and Swahili. Implements a strict `pure_kik` gate so
only clean, single-speaker, pure-Kikuyu conversational turns enter TTS training while
logging all code-switched / dropped turns to an audit JSONL for inspection.

Pipeline:
  1. Decode any local audio/video file (.wav/.m4a/.mp3/.webm/.mp4/.ogg/.flac) to 24 kHz mono
  2. Turn-aware energy + spectral-flatness VAD -> 3.0..18.0 s natural conversational turns
  3. Acoustic prosody profiling per turn (F0 span/std/end-slope, pause ratio, dynamic range, SNR)
  4. Speaker clustering & mid-turn crosstalk rejection using Qwen3-TTS's own ECAPA encoder
  5. Strict Pure-Kikuyu Gate (Dual-ASR + corpus-derived Kikuyu lexicon + English/Swahili blocklist):
       - Primary ASR: Kikuyu MMS-CTC (`kihahu/mms-asr-kik-waxal-ctc` or `facebook/mms-1b-all` kik)
       - Cross-check: Local `whisper-server` (if reachable) AND/OR `facebook/mms-1b-all` `eng`/`swh`
         adapters + lexical Kikuyu purity score built from existing Kikuyu corpora
       - Buckets every turn into `pure_kik`, `cs_kik_en_sw`, or `drop`
  6. Restores Kikuyu Dahl's Law orthography (`kikuyu_orthography.py`) + conservative prosody punctuation
  7. Encodes `pure_kik` turns with Qwen3TTSTokenizer into `train_with_codes.jsonl` / `val_with_codes.jsonl`
"""
from __future__ import annotations

import argparse
import collections
import glob
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
from sklearn.cluster import AgglomerativeClustering
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kikuyu_orthography import apply_kikuyu_orthography

TARGET_SR = 24000
ASR_SR = 16000
AUDIO_EXTS = {".wav", ".m4a", ".mp3", ".webm", ".mp4", ".ogg", ".flac", ".opus", ".aac"}
WORD_RE = re.compile(r"[a-zA-ZĨĩŨũ']+")

# High-frequency English & Kenyan Swahili/Sheng words that should trigger rejection in strict pure_kik mode.
# Intentionally avoids ambiguous words that also exist in Kikuyu (e.g. "na", "ni", "wa", "ya", "ma", "kwa", "no", "in", "at").
STRICT_EN_WORDS = {
    "the", "and", "that", "this", "with", "from", "they", "have", "were", "been", "what", "when",
    "where", "which", "their", "there", "about", "would", "could", "should", "because", "actually",
    "really", "people", "think", "going", "right", "okay", "yeah", "yes", "very", "just", "like",
    "know", "want", "need", "time", "year", "years", "game", "match", "team", "coach", "player",
    "players", "level", "million", "competition", "tournament", "darts", "football", "league",
    "season", "manager", "referee", "stadium", "trophy", "title", "final", "winner", "champion",
    "money", "business", "government", "president", "country",
    "world", "number", "first", "second", "third", "today", "tomorrow", "yesterday", "always",
    "never", "sometimes", "maybe", "problem", "question", "answer", "story", "history", "system",
    "program", "interview", "channel", "subscribe", "comment", "video", "youtube", "thank", "thanks",
    "welcome", "hello", "morning", "evening", "brother", "sister", "friend", "friends", "family",
    "school", "university", "hospital", "church", "police", "court", "office", "market", "road",
    "house", "water", "food", "work", "working", "played", "playing", "winning", "losing", "scored",
    "goal", "goals", "penalty", "defense", "attack", "midfield", "striker", "keeper", "captain",
    "club", "arsenal", "chelsea", "united", "city", "madrid", "liverpool", "barcelona", "premier",
    "champions", "percent", "point", "points",
    "before", "after", "between", "under", "over", "through", "during", "without", "within", "against",
    "something", "nothing", "everything", "everyone", "someone", "anyone", "different", "important",
    "possible", "believe", "understand", "remember", "explain", "support", "change", "start", "started",
}

STRICT_SW_WORDS = {
    "sawa", "lakini", "halafu", "yaani", "kabisa", "kweli", "mambo", "sasa", "hapa", "pale",
    "kwamba", "sababu", "kama", "sana", "tu", "basi", "ndio", "hapana", "ndiyo", "hivi", "hivyo",
    "yeye", "sisi", "nyinyi", "mimi", "wewe", "katika", "kutoka", "mpaka", "hadi", "bila",
    "pamoja", "baada", "kabla", "wakati", "mahali", "watu", "mtu", "kitu", "vitu", "jambo",
    "habari", "asante", "karibu", "tafadhali", "samahani", "pole", "hongera", "mungu",
    "ndugu", "rafiki", "kazi", "pesa", "fedha", "shilingi", "serikali", "nchi", "rais",
    "mchezo", "mechi", "mpira", "uwanja", "kocha", "mchezaji", "wachezaji", "ushindi",
    "shindano", "mashindano", "mwezi", "siku", "leo", "kesho", "jana",
    "lazima", "labda", "tayari", "bado", "tena", "zaidi", "kidogo", "kubwa", "mzuri",
    "nzuri", "mbaya", "mpya", "zamani", "kwanza", "pili", "tatu", "kuja", "kufanya",
    "kusema", "kujua", "kupata", "kuweza", "kutaka", "kuwa", "alikuwa", "walikuwa",
    "amekuwa", "niambie", "unajua", "unaona", "tunasema", "wanasema", "akisema", "kwasababu",
    "ambayo", "ambaye", "ambao", "ambapo", "ambacho", "vile", "vilevile", "pia", "au", "ama",
    "wala", "ingawa", "ijapokuwa", "badala", "kuhusu", "kuhusiana", "zaidi", "hasa", "hata",
}

# Kikuyu interrogative words/particles that strongly indicate a question when prosody/text lacks `?`
KIKUYU_QUESTION_TOKENS = {
    "atĩa", "atia", "nĩkĩ", "niki", "nũũ", "nuu", "kũ", "rĩ", "kĩ", "hihi", "ũrĩkũ", "uriku",
    "ĩrĩkũ", "iriku", "kĩrĩkũ", "kiriku", "marĩkũ", "mariku", "aigana", "ciigana", "kĩigana",
}


def find_ffmpeg_binary() -> str:
    """Locate ffmpeg on PATH or inside sibling `.venv`'s `imageio_ffmpeg` package."""
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    repo_root = Path(__file__).resolve().parents[1]
    candidates = sorted(
        glob.glob(str(repo_root / ".venv/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*"))
        + glob.glob(str(repo_root / ".venv-qwen/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*"))
    )
    for c in candidates:
        if Path(c).is_file():
            return c
    raise RuntimeError("Could not locate `ffmpeg` on PATH or inside `.venv` imageio_ffmpeg.")


def decode_to_mono_24k(src_path: Path, target_sr: int = TARGET_SR) -> np.ndarray:
    """Decode any audio/video file to float32 mono PCM at `target_sr`."""
    if src_path.suffix.lower() == ".wav":
        wav, sr = sf.read(str(src_path), dtype="float32")
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        if sr != target_sr:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
        return wav.astype(np.float32, copy=False)

    ffmpeg_bin = find_ffmpeg_binary()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-c:a",
            "pcm_s16le",
            tmp.name,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg failed on {src_path}: {res.stderr.strip()}")
        wav, _ = sf.read(tmp.name, dtype="float32")
    return wav.astype(np.float32, copy=False)


def build_kikuyu_lexicon(repo_root: Path) -> set[str]:
    """Build a lowercased Kikuyu vocabulary set from existing local Kikuyu corpora."""
    vocab: set[str] = set()
    sources = [
        repo_root / "data/qwen3_tts_kikuyu_80h/train_with_codes.jsonl",
        repo_root / "data/en_kik_mt_v2/train.jsonl",
        repo_root / "data/en_kik_mt/train.jsonl",
    ]
    for src in sources:
        if not src.is_file():
            continue
        with src.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if idx > 120_000:
                    break
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                txt = row.get("text") or row.get("kik") or row.get("target") or ""
                if not txt:
                    msgs = row.get("messages")
                    if isinstance(msgs, list) and msgs:
                        txt = msgs[-1].get("content", "")
                for w in WORD_RE.findall(txt.lower()):
                    w_clean = w.strip("'")
                    if len(w_clean) >= 2:
                        vocab.add(w_clean)
    # Remove any explicit strict EN/SW words that might have leaked into crowdsource texts
    vocab -= STRICT_EN_WORDS
    vocab -= STRICT_SW_WORDS
    return vocab


def strip_diacritics_ascii(text: str) -> str:
    return text.replace("ĩ", "i").replace("ũ", "u").replace("Ĩ", "I").replace("Ũ", "U")


def segment_conversational_turns(
    wav: np.ndarray,
    sr: int,
    *,
    min_sec: float = 3.0,
    max_sec: float = 16.0,
    merge_gap_sec: float = 0.55,
    pad_sec: float = 0.14,
    frame_ms: float = 20.0,
) -> list[tuple[int, int, list[float]]]:
    """Turn-aware VAD returning `(start_sample, end_sample, internal_pause_sec_list)`.

    Uses adaptive RMS energy + spectral flatness to reject silence and tonal music beds,
    then groups closely spaced phrases into natural multi-clause conversational turns
    and splits overly long turns at their deepest internal pause.
    """
    hop = max(1, int(sr * (frame_ms / 1000.0)))
    win = hop * 2
    rms = librosa.feature.rms(y=wav, frame_length=win, hop_length=hop, center=True)[0]
    flatness = librosa.feature.spectral_flatness(y=wav, n_fft=512, hop_length=hop, center=True)[0]
    n_frames = min(len(rms), len(flatness))
    rms = rms[:n_frames]
    flatness = flatness[:n_frames]

    if n_frames < 10 or float(np.max(rms)) < 1e-4:
        return []

    floor = float(np.percentile(rms, 15))
    speech_ref = float(np.percentile(rms, 85))
    thresh = max(floor * 2.6, speech_ref * 0.14, 0.006)
    # Pure white noise has high flatness; speech has moderate flatness (< 0.45)
    active = (rms >= thresh) & (flatness < 0.48)

    # Morphological closing: bridge tiny consonant dips (<= 160 ms)
    bridge_frames = max(1, int(round(0.16 / (frame_ms / 1000.0))))
    i = 0
    while i < n_frames:
        if not active[i]:
            j = i
            while j < n_frames and not active[j]:
                j += 1
            if i > 0 and j < n_frames and (j - i) <= bridge_frames:
                active[i:j] = True
            i = j
        else:
            i += 1

    # Extract raw speech islands
    islands: list[tuple[int, int]] = []
    i = 0
    while i < n_frames:
        if active[i]:
            j = i
            while j < n_frames and active[j]:
                j += 1
            if (j - i) * (frame_ms / 1000.0) >= 0.25:
                islands.append((i, j))
            i = j
        else:
            i += 1

    if not islands:
        return []

    # Merge islands separated by <= merge_gap_sec up to max_sec
    frame_sec = frame_ms / 1000.0
    turns_frames: list[tuple[int, int, list[float]]] = []
    cur_s, cur_e = islands[0]
    cur_pauses: list[float] = []

    for s, e in islands[1:]:
        gap = (s - cur_e) * frame_sec
        proposed_dur = (e - cur_s) * frame_sec
        if gap <= merge_gap_sec and proposed_dur <= max_sec:
            if gap >= 0.22:
                cur_pauses.append(round(gap, 3))
            cur_e = e
        else:
            turns_frames.append((cur_s, cur_e, cur_pauses))
            cur_s, cur_e = s, e
            cur_pauses = []
    turns_frames.append((cur_s, cur_e, cur_pauses))

    # Split any single island longer than max_sec at its lowest-RMS internal dip
    final_segments: list[tuple[int, int, list[float]]] = []
    pad_samp = int(sr * pad_sec)

    def emit_frame_span(fs: int, fe: int, pauses: list[float]) -> None:
        dur = (fe - fs) * frame_sec
        if dur < min_sec:
            return
        if dur <= max_sec:
            s0 = max(0, fs * hop - pad_samp)
            s1 = min(len(wav), fe * hop + pad_samp)
            final_segments.append((s0, s1, pauses))
            return
        # Find deepest RMS valley inside the middle 60% of the span
        m0 = fs + int((fe - fs) * 0.25)
        m1 = fs + int((fe - fs) * 0.75)
        if m1 <= m0 + 4:
            return
        # Smooth RMS over 10 frames (~200 ms) to find a real breath/clause boundary
        seg_rms = np.convolve(rms[m0:m1], np.ones(10) / 10.0, mode="same")
        split_f = m0 + int(np.argmin(seg_rms))
        emit_frame_span(fs, split_f, [])
        emit_frame_span(split_f, fe, [])

    for fs, fe, pauses in turns_frames:
        emit_frame_span(fs, fe, pauses)

    return final_segments


@dataclass
class ProsodyMetrics:
    duration_sec: float
    snr_db: float
    f0_median_hz: float
    f0_p10_p90_st: float
    f0_std_st: float
    f0_end_delta_st: float
    voiced_ratio: float
    pause_ratio: float
    rms_dyn_range_db: float


def measure_turn_prosody(wav: np.ndarray, sr: int = TARGET_SR) -> ProsodyMetrics:
    """Compute acoustic intonation, phrasing, and SNR metrics for a single turn."""
    dur = len(wav) / float(sr)
    rms = librosa.feature.rms(y=wav, frame_length=512, hop_length=256)[0]
    rms_p10 = float(np.percentile(rms, 10)) + 1e-7
    rms_p90 = float(np.percentile(rms, 90)) + 1e-7
    rms_p95 = float(np.percentile(rms, 95)) + 1e-7
    snr_db = float(20.0 * math.log10(rms_p90 / rms_p10))
    rms_dyn_range_db = float(20.0 * math.log10(rms_p95 / max(float(np.percentile(rms, 25)), 1e-7)))
    pause_ratio = float(np.mean(rms < 0.04 * max(float(np.max(rms)), 1e-6)))

    try:
        f0, voiced, _ = librosa.pyin(wav, fmin=65, fmax=420, sr=sr, frame_length=1024, hop_length=256)
        valid = voiced & np.isfinite(f0)
        voiced_ratio = float(np.mean(valid)) if len(valid) else 0.0
        vf0 = f0[valid]
    except Exception:
        vf0 = np.array([], dtype=np.float32)
        voiced_ratio = 0.0

    if len(vf0) < 8:
        return ProsodyMetrics(
            duration_sec=round(dur, 3),
            snr_db=round(snr_db, 2),
            f0_median_hz=0.0,
            f0_p10_p90_st=0.0,
            f0_std_st=0.0,
            f0_end_delta_st=0.0,
            voiced_ratio=round(voiced_ratio, 3),
            pause_ratio=round(pause_ratio, 3),
            rms_dyn_range_db=round(rms_dyn_range_db, 2),
        )

    med = float(np.median(vf0))
    semi = 12.0 * np.log2(vf0 / med)
    # Trim extreme octave-jump outliers (> ±14 st) before computing span
    inliers = semi[np.abs(semi) <= 14.0]
    if len(inliers) < 6:
        inliers = semi
    p10, p90 = np.percentile(inliers, [10, 90])
    n = len(semi)
    mid_med = float(np.median(semi[int(0.20 * n) : int(0.75 * n)]))
    end_med = float(np.median(semi[int(0.85 * n) :]))

    return ProsodyMetrics(
        duration_sec=round(dur, 3),
        snr_db=round(snr_db, 2),
        f0_median_hz=round(med, 1),
        f0_p10_p90_st=round(float(p90 - p10), 2),
        f0_std_st=round(float(np.std(inliers)), 2),
        f0_end_delta_st=round(end_med - mid_med, 2),
        voiced_ratio=round(voiced_ratio, 3),
        pause_ratio=round(pause_ratio, 3),
        rms_dyn_range_db=round(rms_dyn_range_db, 2),
    )


def extract_ecapa_embedding(speaker_encoder: torch.nn.Module, wav_24k: np.ndarray, device: torch.device) -> np.ndarray:
    """Compute normalized ECAPA speaker embedding using Qwen3-TTS's speaker_encoder."""
    from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram

    mel = mel_spectrogram(
        torch.from_numpy(wav_24k).unsqueeze(0),
        n_fft=1024,
        num_mels=128,
        sampling_rate=24000,
        hop_size=256,
        win_size=1024,
        fmin=0,
        fmax=12000,
    ).transpose(1, 2)
    with torch.inference_mode():
        emb = speaker_encoder(mel.to(device=device, dtype=torch.bfloat16))[0].float().cpu().numpy()
    norm = float(np.linalg.norm(emb)) + 1e-8
    return emb / norm


class DualLanguageAsrGate:
    """Kikuyu MMS-CTC ASR + English/Swahili cross-check gate for strict pure-Kikuyu filtering."""

    def __init__(
        self,
        *,
        kik_model_id: str,
        mms_lid_model_id: str,
        device: str,
        whisper_url: str | None = None,
        enable_mms_en_sw_check: bool = True,
    ) -> None:
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        self.device = device
        self.whisper_url = self._probe_whisper(whisper_url) if whisper_url else None
        self.enable_mms_en_sw_check = enable_mms_en_sw_check and (self.whisper_url is None)

        print(f"Loading Kikuyu ASR: {kik_model_id} on {device}...", flush=True)
        try:
            self.kik_proc = AutoProcessor.from_pretrained(kik_model_id, target_lang="kik")
        except Exception:
            self.kik_proc = AutoProcessor.from_pretrained("facebook/mms-1b-all", target_lang="kik")
        try:
            self.kik_model = Wav2Vec2ForCTC.from_pretrained(kik_model_id, target_lang="kik")
        except Exception:
            self.kik_model = Wav2Vec2ForCTC.from_pretrained(kik_model_id)
        self.kik_model.eval().to(device)

        self.mms_multi_model = None
        self.mms_multi_proc = None
        if self.enable_mms_en_sw_check:
            if kik_model_id == mms_lid_model_id:
                self.mms_multi_model = self.kik_model
                self.mms_multi_proc = self.kik_proc
            else:
                print(f"Loading MMS-1B multi-adapter LID ({mms_lid_model_id}) for eng/swh check...", flush=True)
                self.mms_multi_proc = AutoProcessor.from_pretrained(mms_lid_model_id, target_lang="eng")
                self.mms_multi_model = Wav2Vec2ForCTC.from_pretrained(mms_lid_model_id, target_lang="eng")
                self.mms_multi_model.eval().to(device)

    @staticmethod
    def _probe_whisper(url: str) -> str | None:
        import requests

        try:
            base = url.rsplit("/", 1)[0]
            r = requests.get(base + "/health", timeout=1.5)
            if r.status_code < 500:
                print(f"Using local whisper-server at {url} for EN/SW cross-check.", flush=True)
                return url
        except Exception:
            pass
        return None

    def _run_ctc(self, model: Any, processor: Any, wav_16k: np.ndarray) -> tuple[str, float]:
        inputs = processor(wav_16k, sampling_rate=ASR_SR, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(self.device)
        with torch.inference_mode():
            logits = model(input_values).logits[0]  # (T, V)
            probs = torch.softmax(logits.float(), dim=-1)
            max_probs, pred_ids = probs.max(dim=-1)
        blank_id = processor.tokenizer.pad_token_id
        non_blank = pred_ids != blank_id
        conf = float(max_probs[non_blank].mean().item()) if non_blank.any() else 0.0
        text = processor.batch_decode(pred_ids.unsqueeze(0))[0].strip()
        return text, round(conf, 4)

    def _run_whisper_check(self, wav_16k: np.ndarray) -> dict[str, Any] | None:
        import requests

        if not self.whisper_url:
            return None
        buf = io.BytesIO()
        sf.write(buf, wav_16k, ASR_SR, format="WAV", subtype="PCM_16")
        buf.seek(0)
        try:
            resp = requests.post(
                self.whisper_url,
                files={"file": ("turn.wav", buf.read(), "audio/wav")},
                data={"response_format": "verbose_json", "temperature": "0.0"},
                timeout=20,
            )
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            return None
        return None

    def transcribe_and_score(
        self,
        wav_24k: np.ndarray,
        kik_lexicon: set[str],
        kik_lexicon_ascii: set[str],
    ) -> dict[str, Any]:
        wav_16k = librosa.resample(wav_24k, orig_sr=TARGET_SR, target_sr=ASR_SR)
        kik_text, kik_conf = self._run_ctc(self.kik_model, self.kik_proc, wav_16k)

        en_text, en_conf = "", 0.0
        sw_text, sw_conf = "", 0.0
        whisper_lang, whisper_text, whisper_avg_logprob = "", "", -9.9

        if self.whisper_url:
            wres = self._run_whisper_check(wav_16k)
            if isinstance(wres, dict):
                whisper_lang = str(wres.get("language") or "").lower()
                whisper_text = str(wres.get("text") or "").strip()
                segs = wres.get("segments") or []
                if segs:
                    whisper_avg_logprob = float(np.mean([s.get("avg_logprob", -2.0) for s in segs]))
        elif self.mms_multi_model is not None and self.mms_multi_proc is not None:
            for lang in ("eng", "swh"):
                self.mms_multi_proc.tokenizer.set_target_lang(lang)
                self.mms_multi_model.load_adapter(lang)
                t, c = self._run_ctc(self.mms_multi_model, self.mms_multi_proc, wav_16k)
                if lang == "eng":
                    en_text, en_conf = t, c
                else:
                    sw_text, sw_conf = t, c
            if self.mms_multi_model is self.kik_model:
                self.kik_proc.tokenizer.set_target_lang("kik")
                self.kik_model.load_adapter("kik")

        # Lexical purity analysis on Kikuyu transcript + cross-check transcripts
        kik_words = [w.strip("'") for w in WORD_RE.findall(kik_text.lower()) if w.strip("'")]
        n_words = len(kik_words)
        kik_hits = 0
        strict_non_kik_hits: list[str] = []
        for w in kik_words:
            w_asc = strip_diacritics_ascii(w)
            if w in STRICT_EN_WORDS or w in STRICT_SW_WORDS:
                strict_non_kik_hits.append(w)
            elif (w in kik_lexicon) or (w_asc in kik_lexicon_ascii) or ("ĩ" in w or "ũ" in w):
                kik_hits += 1

        # Also check if English/Swahili cross-check detected real high-confidence English/Swahili words
        alt_en_sw_hits: list[str] = []
        check_blob = " ".join(x for x in (whisper_text, en_text if en_conf >= 0.78 else "", sw_text if sw_conf >= 0.78 else "") if x)
        if check_blob:
            for w in WORD_RE.findall(check_blob.lower()):
                if len(w) >= 4 and (w in STRICT_EN_WORDS or w in STRICT_SW_WORDS):
                    alt_en_sw_hits.append(w)

        kik_word_ratio = (kik_hits / n_words) if n_words > 0 else 0.0
        best_other_conf = max(en_conf, sw_conf)
        conf_margin = round(kik_conf - best_other_conf, 4)

        return {
            "kik_text_raw": kik_text,
            "kik_conf": kik_conf,
            "en_conf": en_conf,
            "sw_conf": sw_conf,
            "conf_margin": conf_margin,
            "whisper_lang": whisper_lang,
            "whisper_text": whisper_text,
            "whisper_avg_logprob": round(whisper_avg_logprob, 3),
            "n_words": n_words,
            "kik_word_ratio": round(kik_word_ratio, 3),
            "strict_non_kik_hits": sorted(set(strict_non_kik_hits)),
            "alt_en_sw_hits": sorted(set(alt_en_sw_hits)),
        }


def restore_conversational_punctuation(text: str, prosody: ProsodyMetrics) -> str:
    """Apply Dahl's Law + conservative sentence-final punctuation from Kikuyu syntax & F0 contour."""
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    text = apply_kikuyu_orthography(text)
    # Capitalize first character cleanly
    text = text[0].upper() + text[1:]

    if text[-1] in ".?!":
        return text

    tokens = [w.strip("'") for w in WORD_RE.findall(text.lower())]
    has_q_particle = any(t in KIKUYU_QUESTION_TOKENS for t in tokens)
    if (has_q_particle and prosody.f0_end_delta_st > -1.2) or prosody.f0_end_delta_st >= 2.2:
        return text + "?"
    if prosody.f0_p10_p90_st >= 12.0 and prosody.rms_dyn_range_db >= 16.0:
        return text + "!"
    return text + "."


def classify_pure_kikuyu(
    asr_info: dict[str, Any],
    prosody: ProsodyMetrics,
    half_spk_cos: float,
    *,
    min_kik_conf: float,
    min_kik_ratio: float,
    min_snr_db: float,
    min_half_cos: float,
) -> tuple[str, str]:
    """Return `(bucket, reason)` where bucket is `pure_kik`, `cs_kik_en_sw`, or `drop`."""
    if prosody.snr_db < min_snr_db:
        return "drop", f"low_snr({prosody.snr_db:.1f}dB)"
    if prosody.voiced_ratio < 0.30:
        return "drop", f"low_voiced({prosody.voiced_ratio:.2f})"
    if half_spk_cos < min_half_cos:
        return "drop", f"crosstalk_or_switch(cos={half_spk_cos:.2f})"
    if asr_info["n_words"] < 3:
        return "drop", f"too_short({asr_info['n_words']}w)"
    if asr_info["kik_conf"] < min_kik_conf:
        return "drop", f"low_kik_ctc_conf({asr_info['kik_conf']:.2f})"

    # Whisper high-confidence English/Swahili rejection
    if asr_info["whisper_lang"] in ("en", "english") and asr_info["whisper_avg_logprob"] > -0.55:
        return "cs_kik_en_sw", f"whisper_en(lp={asr_info['whisper_avg_logprob']})"

    # Strict lexical English/Swahili blocklist in Kikuyu output or high-conf alt ASR
    if asr_info["strict_non_kik_hits"]:
        return "cs_kik_en_sw", f"non_kik_words({','.join(asr_info['strict_non_kik_hits'][:4])})"
    if len(asr_info["alt_en_sw_hits"]) >= 2:
        return "cs_kik_en_sw", f"alt_asr_en_sw({','.join(asr_info['alt_en_sw_hits'][:4])})"
    if asr_info["conf_margin"] < -0.04:
        return "cs_kik_en_sw", f"other_lang_higher_ctc(margin={asr_info['conf_margin']})"
    if asr_info["kik_word_ratio"] < min_kik_ratio:
        return "cs_kik_en_sw", f"low_kik_lex_ratio({asr_info['kik_word_ratio']:.2f})"

    return "pure_kik", "ok"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract pure-Kikuyu conversational turns, prosody metrics, and Qwen3-TTS 12Hz codes."
    )
    parser.add_argument("--input", required=True, help="Local audio/video file or directory of Kikuyu recordings.")
    parser.add_argument("--output-dir", default="data/qwen3_tts_kikuyu_conv")
    parser.add_argument("--init-model-path", default="models/Qwen3-TTS-12Hz-1.7B-Base-HF")
    parser.add_argument("--asr-model-id", default="facebook/mms-1b-all", help="Kikuyu MMS CTC model or HF repo (e.g. kihahu/mms-asr-kik-waxal-ctc or facebook/mms-1b-all)")
    parser.add_argument("--mms-lid-model-id", default="facebook/mms-1b-all")
    parser.add_argument("--whisper-url", default="http://127.0.0.1:8081/inference", help="Optional local whisper-server endpoint (auto-skipped if offline)")
    parser.add_argument("--disable-en-sw-adapter-check", action="store_true", help="Skip MMS eng/swh adapter cross-check (faster, lexical filter still active)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--min-sec", type=float, default=3.0)
    parser.add_argument("--max-sec", type=float, default=16.0)
    parser.add_argument("--min-kik-conf", type=float, default=0.70)
    parser.add_argument("--min-kik-ratio", type=float, default=0.82)
    parser.add_argument("--min-snr-db", type=float, default=12.0)
    parser.add_argument("--min-half-cos", type=float, default=0.65)
    parser.add_argument("--cluster-dist-thresh", type=float, default=0.35)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--max-turns", type=int, default=0, help="Optional cap for fast smoke tests (0 = unlimited)")
    parser.add_argument("--prosody-only", action="store_true", help="Skip ASR & codec encoding; only segment and profile intonation/F0")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    in_path = Path(args.input).expanduser().resolve()
    if in_path.is_file():
        audio_files = [in_path]
    elif in_path.is_dir():
        audio_files = sorted(p for p in in_path.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    else:
        raise SystemExit(f"Input path not found: {in_path}")
    if not audio_files:
        raise SystemExit(f"No audio files found under {in_path}")

    out_dir = Path(args.output_dir).resolve()
    clips_dir = out_dir / "clips"
    refs_dir = out_dir / "speaker_refs"
    clips_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Step 1: Segment all audio files & measure acoustic prosody
    raw_turns: list[dict[str, Any]] = []
    for af in audio_files:
        print(f"Decoding & segmenting {af.name}...", flush=True)
        wav = decode_to_mono_24k(af, TARGET_SR)
        segs = segment_conversational_turns(wav, TARGET_SR, min_sec=args.min_sec, max_sec=args.max_sec)
        print(f"  {af.name}: {len(wav)/TARGET_SR/60:.2f} min -> {len(segs)} candidate turns", flush=True)
        for idx, (s0, s1, pauses) in enumerate(segs):
            if args.max_turns > 0 and len(raw_turns) >= args.max_turns:
                break
            seg_wav = wav[s0:s1].copy()
            peak = float(np.max(np.abs(seg_wav)))
            if peak < 0.005:
                continue
            seg_wav = (seg_wav * (0.72 / peak)).astype(np.float32)
            pros = measure_turn_prosody(seg_wav, TARGET_SR)
            raw_turns.append(
                {
                    "source_file": af.stem,
                    "turn_idx": idx,
                    "start_sec": round(s0 / float(TARGET_SR), 2),
                    "end_sec": round(s1 / float(TARGET_SR), 2),
                    "internal_pauses": pauses,
                    "wav": seg_wav,
                    "prosody": pros,
                }
            )
        if args.max_turns > 0 and len(raw_turns) >= args.max_turns:
            break

    if not raw_turns:
        raise SystemExit("No candidate speech turns found.")

    prosody_summary = {
        "input_files": [str(f) for f in audio_files],
        "candidate_turns": len(raw_turns),
        "total_candidate_minutes": round(sum(t["prosody"].duration_sec for t in raw_turns) / 60.0, 2),
        "median_duration_sec": round(float(np.median([t["prosody"].duration_sec for t in raw_turns])), 2),
        "median_f0_span_p10_p90_st": round(float(np.median([t["prosody"].f0_p10_p90_st for t in raw_turns if t["prosody"].f0_p10_p90_st > 0] or [0.0])), 2),
        "median_f0_std_st": round(float(np.median([t["prosody"].f0_std_st for t in raw_turns if t["prosody"].f0_std_st > 0] or [0.0])), 2),
        "median_end_delta_st": round(float(np.median([t["prosody"].f0_end_delta_st for t in raw_turns])), 2),
        "pct_rising_endings": round(100.0 * float(np.mean([t["prosody"].f0_end_delta_st > 1.0 for t in raw_turns])), 1),
        "median_snr_db": round(float(np.median([t["prosody"].snr_db for t in raw_turns])), 2),
    }
    (out_dir / "prosody_report.json").write_text(json.dumps(prosody_summary, indent=2), encoding="utf-8")
    print("Prosody summary:", json.dumps(prosody_summary, indent=2), flush=True)

    if args.prosody_only:
        return

    # Step 2: Load Qwen3-TTS speaker_encoder + speech_tokenizer for clustering & 12Hz encoding
    from qwen_tts import Qwen3TTSModel, Qwen3TTSTokenizer

    print(f"Loading Qwen3-TTS speaker_encoder from {args.init_model_path}...", flush=True)
    qwen_wrapper = Qwen3TTSModel.from_pretrained(
        args.init_model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=str(device),
    )
    speaker_encoder = qwen_wrapper.model.speaker_encoder.eval()

    embs = []
    for t in tqdm(raw_turns, desc="ECAPA speaker clustering"):
        w = t["wav"]
        emb = extract_ecapa_embedding(speaker_encoder, w, device)
        embs.append(emb)
        # Half-turn consistency check to reject mid-turn speaker switches / crosstalk
        if len(w) >= int(TARGET_SR * 4.0):
            mid = len(w) // 2
            e1 = extract_ecapa_embedding(speaker_encoder, w[:mid], device)
            e2 = extract_ecapa_embedding(speaker_encoder, w[mid:], device)
            t["half_spk_cos"] = round(float(np.dot(e1, e2)), 3)
        else:
            t["half_spk_cos"] = 1.0

    # Cluster speakers per source recording so unrelated shows don't merge accidentally
    by_src: dict[str, list[int]] = collections.defaultdict(list)
    for i, t in enumerate(raw_turns):
        by_src[t["source_file"]].append(i)

    for src_stem, idxs in by_src.items():
        if len(idxs) == 1:
            raw_turns[idxs[0]]["speaker_id"] = f"conv_{src_stem}_spk0"
            continue
        mat = np.stack([embs[i] for i in idxs], axis=0)
        clust = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=args.cluster_dist_thresh,
        )
        labels = clust.fit_predict(mat)
        for i, lbl in zip(idxs, labels):
            raw_turns[i]["speaker_id"] = f"conv_{src_stem}_spk{int(lbl)}"

    # Release main TTS model before loading ASR so VRAM stays lean
    del qwen_wrapper, speaker_encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Step 3: Build Kikuyu lexicon & run Dual-ASR strict pure-Kikuyu gate
    print("Building Kikuyu lexicon from local corpora...", flush=True)
    kik_lexicon = build_kikuyu_lexicon(repo_root)
    kik_lexicon_ascii = {strip_diacritics_ascii(w) for w in kik_lexicon}
    print(f"Kikuyu lexicon size: {len(kik_lexicon):,} words", flush=True)

    asr_gate = DualLanguageAsrGate(
        kik_model_id=args.asr_model_id,
        mms_lid_model_id=args.mms_lid_model_id,
        device=str(device),
        whisper_url=args.whisper_url,
        enable_mms_en_sw_check=not args.disable_en_sw_adapter_check,
    )

    bucket_counts = collections.Counter()
    drop_reasons = collections.Counter()
    accepted_turns: list[dict[str, Any]] = []
    audit_path = out_dir / "audit_all_turns.jsonl"

    with audit_path.open("w", encoding="utf-8") as audit_fh:
        for t in tqdm(raw_turns, desc="Dual-ASR pure-Kikuyu filter"):
            asr_info = asr_gate.transcribe_and_score(t["wav"], kik_lexicon, kik_lexicon_ascii)
            bucket, reason = classify_pure_kikuyu(
                asr_info,
                t["prosody"],
                t["half_spk_cos"],
                min_kik_conf=args.min_kik_conf,
                min_kik_ratio=args.min_kik_ratio,
                min_snr_db=args.min_snr_db,
                min_half_cos=args.min_half_cos,
            )
            bucket_counts[bucket] += 1
            if bucket != "pure_kik":
                drop_reasons[reason.split("(")[0]] += 1

            clean_txt = restore_conversational_punctuation(asr_info["kik_text_raw"], t["prosody"])
            audit_row = {
                "source_file": t["source_file"],
                "turn_idx": t["turn_idx"],
                "start_sec": t["start_sec"],
                "end_sec": t["end_sec"],
                "speaker_id": t["speaker_id"],
                "half_spk_cos": t["half_spk_cos"],
                "bucket": bucket,
                "reason": reason,
                "text": clean_txt,
                "prosody": asdict(t["prosody"]),
                "asr": asr_info,
            }
            audit_fh.write(json.dumps(audit_row, ensure_ascii=False) + "\n")

            if bucket == "pure_kik" and clean_txt:
                t["text"] = clean_txt
                t["asr"] = asr_info
                accepted_turns.append(t)

    del asr_gate
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Filter summary: {dict(bucket_counts)} | reject reasons: {dict(drop_reasons)}", flush=True)
    if not accepted_turns:
        print("No turns passed the strict pure_kik gate. Inspect audit_all_turns.jsonl to tune thresholds.", flush=True)
        return

    # Step 4: Save WAVs, pick best expressive 5–8s speaker reference per speaker, encode 12 Hz codes
    best_ref_score: dict[str, tuple[float, Path]] = {}
    for t in accepted_turns:
        clip_name = f"{t['speaker_id']}_{t['turn_idx']:05d}.wav"
        clip_path = clips_dir / clip_name
        sf.write(clip_path, t["wav"], TARGET_SR, subtype="PCM_16")
        t["audio_path"] = str(clip_path)

        # Ideal reference: ~6.5s, high SNR, expressive pitch span (>= 6 st), high CTC confidence
        p = t["prosody"]
        score = abs(p.duration_sec - 6.5) - 0.15 * min(p.f0_p10_p90_st, 12.0) - 0.05 * min(p.snr_db, 30.0)
        spk = t["speaker_id"]
        if spk not in best_ref_score or score < best_ref_score[spk][0]:
            ref_path = refs_dir / f"{spk}.wav"
            # Keep clean 5..8s natural clip (don't pad silence if already >= 5s)
            ref_wav = t["wav"][: int(TARGET_SR * 8.0)]
            sf.write(ref_path, ref_wav, TARGET_SR, subtype="PCM_16")
            (refs_dir / f"{spk}.txt").write_text(t["text"] + "\n", encoding="utf-8")
            best_ref_score[spk] = (score, ref_path)

    tokenizer_path = str(Path(args.init_model_path) / "speech_tokenizer")
    print(f"Encoding {len(accepted_turns)} pure_kik turns with Qwen3TTSTokenizer ({tokenizer_path})...", flush=True)
    tok = Qwen3TTSTokenizer.from_pretrained(tokenizer_path, device_map=str(device))

    encoded_rows: list[dict[str, Any]] = []
    batch_size = 16
    for i in tqdm(range(0, len(accepted_turns), batch_size), desc="12Hz codec encode"):
        chunk = accepted_turns[i : i + batch_size]
        with torch.inference_mode():
            enc = tok.encode([c["wav"] for c in chunk], sr=TARGET_SR)
        for c, code in zip(chunk, enc.audio_codes):
            encoded_rows.append(
                {
                    "audio": c["audio_path"],
                    "text": c["text"],
                    "ref_audio": str(best_ref_score[c["speaker_id"]][1]),
                    "speaker_id": c["speaker_id"],
                    "source": "conv_pure_kik",
                    "duration_sec": c["prosody"].duration_sec,
                    "prosody": asdict(c["prosody"]),
                    "audio_codes": code.detach().cpu().tolist(),
                }
            )

    # Deterministic train/val split stratified by speaker
    val_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    by_spk: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in encoded_rows:
        by_spk[r["speaker_id"]].append(r)
    for spk, items in by_spk.items():
        n_val = max(1, int(round(len(items) * args.val_fraction))) if len(items) >= 4 else 0
        val_rows.extend(items[:n_val])
        train_rows.extend(items[n_val:])

    train_jsonl = out_dir / "train_with_codes.jsonl"
    val_jsonl = out_dir / "val_with_codes.jsonl"
    with train_jsonl.open("w", encoding="utf-8") as fh:
        for r in train_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_jsonl.open("w", encoding="utf-8") as fh:
        for r in val_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    final_summary = {
        "prosody_all_candidates": prosody_summary,
        "buckets": dict(bucket_counts),
        "reject_reasons": dict(drop_reasons),
        "accepted_pure_kik_turns": len(encoded_rows),
        "accepted_pure_kik_hours": round(sum(r["duration_sec"] for r in encoded_rows) / 3600.0, 3),
        "unique_speakers": len(by_spk),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_jsonl": str(train_jsonl),
        "val_jsonl": str(val_jsonl),
        "audit_jsonl": str(audit_path),
    }
    (out_dir / "prep_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    print(json.dumps(final_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
