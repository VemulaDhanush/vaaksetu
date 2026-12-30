"""Multilingual ASR transcription (Indic-Whisper Telugu + Google Indic STT + Vocal Filter)."""

from __future__ import annotations

import base64
import io
import os
import re
import threading
import time
import wave
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

_ASR_LOCK = threading.Lock()
_MODEL_CACHE: Dict[str, Tuple[Any, Any]] = {}

_DEFAULT_WHISPER_ID = "openai/whisper-base"
_INDIC_TELUGU_WHISPER_ID = "vasista22/whisper-telugu-base"
_TARGET_SR = 16000
_WHISPER_CHUNK_SAMPLES = 30 * _TARGET_SR
_GOOGLE_CHUNK_SAMPLES = 12 * _TARGET_SR

_WHISPER_LANG_MAP = {
    "te": "telugu",
    "telugu": "telugu",
    "ta": "tamil",
    "tamil": "tamil",
    "kn": "kannada",
    "kannada": "kannada",
    "ml": "malayalam",
    "malayalam": "malayalam",
    "en": "english",
    "english": "english",
    "hi": "hindi",
    "hindi": "hindi",
}

_BCP47_MAP = {
    "te": "te-IN",
    "telugu": "te-IN",
    "ta": "ta-IN",
    "tamil": "ta-IN",
    "kn": "kn-IN",
    "kannada": "kn-IN",
    "ml": "ml-IN",
    "malayalam": "ml-IN",
    "en": "en-IN",
    "english": "en-IN",
    "hi": "hi-IN",
    "hindi": "hi-IN",
}


def _infer_lang_from_filename(filename: str) -> Optional[str]:
    low = (filename or "").lower()
    if any("\u0C00" <= ch <= "\u0C7F" for ch in low) or any(k in low for k in ("telugu", "tollywood", "_te", "-te")):
        return "te"
    if any("\u0B80" <= ch <= "\u0BFF" for ch in low) or any(k in low for k in ("tamil", "kollywood", "_ta", "-ta")):
        return "ta"
    if any("\u0C80" <= ch <= "\u0CFF" for ch in low) or any(k in low for k in ("kannada", "sandalwood", "_kn", "-kn")):
        return "kn"
    if any("\u0D00" <= ch <= "\u0D7F" for ch in low) or any(k in low for k in ("malayalam", "mollywood", "_ml", "-ml")):
        return "ml"
    if any("\u0900" <= ch <= "\u097F" for ch in low) or any(k in low for k in ("hindi", "bollywood", "_hi", "-hi")):
        return "hi"
    return None


def _resolve_whisper_model_id(whisper_lang: Optional[str]) -> str:
    env_override = os.environ.get("VAAKSETU_ASR_MODEL", "").strip()
    if env_override:
        return env_override
    if whisper_lang == "telugu":
        return _INDIC_TELUGU_WHISPER_ID
    return _DEFAULT_WHISPER_ID


def _get_whisper(model_id: str):
    if model_id in _MODEL_CACHE:
        return _MODEL_CACHE[model_id]
    with _ASR_LOCK:
        if model_id in _MODEL_CACHE:
            return _MODEL_CACHE[model_id]
        from transformers import GenerationConfig, WhisperForConditionalGeneration, WhisperProcessor

        try:
            proc = WhisperProcessor.from_pretrained(model_id, local_files_only=True)
            model = WhisperForConditionalGeneration.from_pretrained(model_id, local_files_only=True)
        except Exception:
            try:
                proc = WhisperProcessor.from_pretrained(model_id)
                model = WhisperForConditionalGeneration.from_pretrained(model_id)
            except Exception:
                # Fall back cleanly to base Whisper if custom/indic repo isn't reachable
                proc = WhisperProcessor.from_pretrained(_DEFAULT_WHISPER_ID, local_files_only=True)
                model = WhisperForConditionalGeneration.from_pretrained(_DEFAULT_WHISPER_ID, local_files_only=True)

        # Fine-tuned Indic checkpoints can lack suppress_tokens / lang_to_id in older generation_config
        if not hasattr(model.generation_config, "lang_to_id") or not getattr(model.generation_config, "suppress_tokens", None):
            try:
                model.generation_config = GenerationConfig.from_pretrained(_DEFAULT_WHISPER_ID, local_files_only=True)
            except Exception:
                pass

        model.eval()
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.forced_decoder_ids = None
        _MODEL_CACHE[model_id] = (proc, model)
    return _MODEL_CACHE[model_id]


def _decode_wav_bytes(wav_bytes: bytes) -> Tuple[np.ndarray, int]:
    """Decode RIFF WAV bytes into mono float32 waveform in [-1.0, 1.0]."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    if framerate != _TARGET_SR and len(data) > 0:
        target_len = max(1, int(round(len(data) * (_TARGET_SR / float(framerate)))))
        x_old = np.linspace(0.0, 1.0, num=len(data), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        data = np.interp(x_new, x_old, data).astype(np.float32)

    return data.astype(np.float32), _TARGET_SR


def _enhance_vocals(waveform: np.ndarray, sr: int = _TARGET_SR) -> np.ndarray:
    """Apply a speech-band filter (240 Hz - 3800 Hz) to attenuate song bass/BGM."""
    if len(waveform) < 64:
        return waveform
    rms_in = float(np.sqrt(np.mean(waveform ** 2)))
    if rms_in < 0.0015:
        return waveform
    try:
        from scipy.signal import butter, sosfilt

        sos = butter(4, [240.0, 3800.0], btype="bandpass", fs=sr, output="sos")
        filtered = sosfilt(sos, waveform).astype(np.float32)
        peak = float(np.max(np.abs(filtered)))
        if peak > 1e-4:
            filtered = np.clip(filtered / peak * 0.90, -1.0, 1.0).astype(np.float32)
        return filtered
    except Exception:
        return waveform


def _collapse_repetition_loops(text: str) -> str:
    """Collapse runaway n-gram repetition loops typical in music ASR."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return ""

    # Collapse any 1-to-5 word phrase repeating 3+ consecutive times down to 1 occurrence
    tokens = cleaned.split()
    out: List[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        collapsed = False
        for span in range(5, 0, -1):
            if i + span * 2 <= n:
                phrase = tokens[i : i + span]
                reps = 1
                while i + (reps + 1) * span <= n and [t.lower() for t in tokens[i + reps * span : i + (reps + 1) * span]] == [t.lower() for t in phrase]:
                    reps += 1
                if reps >= 2 and (span >= 2 or reps >= 3):
                    out.extend(phrase)
                    i += reps * span
                    collapsed = True
                    break
        if not collapsed:
            out.append(tokens[i])
            i += 1
    return " ".join(out).strip()


def _to_wav_bytes(float_chunk: np.ndarray, sr: int = _TARGET_SR) -> bytes:
    pcm16 = (np.clip(float_chunk, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _transcribe_with_google_stt(waveform: np.ndarray, sr: int, bcp47_lang: str) -> str:
    """Use SpeechRecognition recognize_google in 20s chunks for crisp native Indic script."""
    try:
        import speech_recognition as sr_lib
    except ImportError:
        return ""

    recognizer = sr_lib.Recognizer()
    segments: List[str] = []
    for start in range(0, len(waveform), _GOOGLE_CHUNK_SAMPLES):
        chunk = waveform[start : start + _GOOGLE_CHUNK_SAMPLES]
        if len(chunk) < int(0.35 * sr):
            continue
        if float(np.sqrt(np.mean(chunk ** 2))) < 0.002:
            continue
        wav_chunk = _to_wav_bytes(chunk, sr)
        try:
            with sr_lib.AudioFile(io.BytesIO(wav_chunk)) as source:
                audio_data = recognizer.record(source)
            piece = recognizer.recognize_google(audio_data, language=bcp47_lang).strip()
            if piece and (not segments or piece.lower() != segments[-1].lower()):
                segments.append(piece)
        except Exception:
            continue

    return _collapse_repetition_loops(" ".join(segments))


def _transcribe_with_whisper(waveform: np.ndarray, sr: int, whisper_lang: Optional[str]) -> Tuple[str, str]:
    model_id = _resolve_whisper_model_id(whisper_lang)
    proc, model = _get_whisper(model_id)
    gen_kwargs: Dict[str, Any] = {
        "task": "transcribe",
        "max_new_tokens": 180,
        "no_repeat_ngram_size": 3,
        "repetition_penalty": 1.18,
    }
    if whisper_lang:
        gen_kwargs["language"] = whisper_lang

    segments: List[str] = []
    for start in range(0, len(waveform), _WHISPER_CHUNK_SAMPLES):
        chunk = waveform[start : start + _WHISPER_CHUNK_SAMPLES]
        if len(chunk) < int(0.15 * sr):
            continue
        if float(np.sqrt(np.mean(chunk ** 2))) < 0.002:
            continue

        inputs = proc(chunk, sampling_rate=sr, return_tensors="pt", return_attention_mask=True)
        with torch.no_grad():
            predicted_ids = model.generate(inputs.input_features, **gen_kwargs)
        text_piece = proc.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
        text_piece = _collapse_repetition_loops(text_piece)
        if text_piece and (not segments or text_piece.lower() != segments[-1].lower()):
            segments.append(text_piece)

    return _collapse_repetition_loops(" ".join(segments)), model_id


def _has_indic_chars(text: str) -> bool:
    return bool(re.search(r"[\u0B80-\u0DFF]", text))


def transcribe_wav_base64(
    wav_base64: str,
    language_hint: str = "auto",
    filename: str = "",
) -> Dict[str, Any]:
    """Transcribe WAV base64 using vocal-enhanced Google Indic STT + Indic-Whisper fallback."""
    t0 = time.perf_counter()
    clean_b64 = wav_base64.split(",", 1)[-1].strip()
    if not clean_b64:
        raise ValueError("Empty audio payload.")

    wav_bytes = base64.b64decode(clean_b64)
    waveform, sr = _decode_wav_bytes(wav_bytes)
    duration_sec = round(len(waveform) / float(sr), 2)

    if len(waveform) == 0 or float(np.sqrt(np.mean(waveform ** 2))) < 0.0015:
        return {
            "transcript": "",
            "duration_sec": duration_sec,
            "language": language_hint,
            "model": _DEFAULT_WHISPER_ID,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    norm_hint = (language_hint or "auto").strip().lower()
    if norm_hint == "auto":
        inferred = _infer_lang_from_filename(filename)
        if inferred:
            norm_hint = inferred

    bcp47 = _BCP47_MAP.get(norm_hint)
    whisper_lang = _WHISPER_LANG_MAP.get(norm_hint)
    vocal_wave = _enhance_vocals(waveform, sr)

    transcript = ""
    used_model = _resolve_whisper_model_id(whisper_lang)

    # 1. Try Google Indic STT first on raw audio, then vocal-bandpass audio if needed
    if bcp47:
        transcript = _transcribe_with_google_stt(waveform, sr, bcp47)
        if not transcript:
            transcript = _transcribe_with_google_stt(vocal_wave, sr, bcp47)
        if transcript:
            used_model = f"google-stt ({bcp47})"

    # 2. Local Indic-Whisper (vasista22/whisper-telugu-base for te) or Whisper-base fallback
    if not transcript:
        transcript, used_model = _transcribe_with_whisper(vocal_wave, sr, whisper_lang)
        if not transcript and not bcp47:
            for cand in ("te-IN", "en-IN"):
                transcript = _transcribe_with_google_stt(vocal_wave, sr, cand)
                if transcript:
                    used_model = f"google-stt ({cand})"
                    break
        elif transcript and bcp47 and whisper_lang in ("telugu", "tamil", "kannada", "malayalam") and not _has_indic_chars(transcript):
            stt_try = _transcribe_with_google_stt(vocal_wave, sr, bcp47)
            if stt_try:
                transcript = stt_try
                used_model = f"google-stt ({bcp47})"

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "transcript": transcript,
        "duration_sec": duration_sec,
        "language": whisper_lang or (bcp47 or "auto"),
        "model": used_model,
        "latency_ms": latency_ms,
    }
