import React, { useEffect, useRef, useState } from "react";
import { analyzePost, EMOTION_EMOJIS, exportAcademicReport, extractDocumentText, extractImageOcr, LANGUAGE_LABELS, normalizePercentages, OFFENSIVE_EMOJIS, SENTIMENT_EMOJIS, transcribeUploadedAudio } from "../utils/nlpClient.js";
import { encodeAudioFileToWavBase64, extractAudioMetadata } from "../utils/audioMetadata.js";
import {
  AudioIcon,
  DocumentIcon,
  ImageIcon,
  MicIcon,
  PrintIcon,
  SparklesIcon,
  TextDocIcon,
} from "./Icons.jsx";

const SENT_COLORS = {
  Positive: "bg-emerald-500",
  Negative: "bg-rose-500",
  Neutral: "bg-slate-500",
  "Mixed-Feelings": "bg-amber-500",
};

const EMO_COLORS = {
  Joy: "bg-emerald-500",
  Anger: "bg-rose-500",
  Sadness: "bg-blue-500",
  Fear: "bg-violet-500",
  Surprise: "bg-amber-500",
  Disgust: "bg-pink-500",
};

const SENT_TEXT_COLORS = {
  Positive: "text-emerald-600 dark:text-emerald-400",
  Negative: "text-rose-600 dark:text-rose-400",
  Neutral: "text-slate-600 dark:text-slate-300",
  "Mixed-Feelings": "text-amber-600 dark:text-amber-400",
};

const EMO_TEXT_COLORS = {
  Joy: "text-emerald-600 dark:text-emerald-400",
  Anger: "text-rose-600 dark:text-rose-400",
  Sadness: "text-blue-600 dark:text-blue-400",
  Fear: "text-violet-600 dark:text-violet-400",
  Surprise: "text-amber-600 dark:text-amber-400",
  Disgust: "text-pink-600 dark:text-pink-400",
};

function confidenceBadgeClass(pctValue) {
  const num = Number(pctValue) || 0;
  if (num >= 75) {
    return "bg-emerald-50 dark:bg-emerald-500/20 text-emerald-700 dark:text-emerald-300";
  }
  if (num >= 50) {
    return "bg-amber-50 dark:bg-amber-500/20 text-amber-700 dark:text-amber-300";
  }
  return "bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300";
}

function SpinnerIcon({ className = "w-4 h-4" }) {
  return (
    <svg className={`${className} animate-spin`} viewBox="0 0 24 24" fill="none">
      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z" />
    </svg>
  );
}

export default function StudioTab({
  user,
  text,
  setText,
  langHint,
  setLangHint,
  backbone,
  setBackbone,
  lastResult,
  setLastResult,
  onRecordSaved,
}) {
  const [inputMode, setInputMode] = useState("text");
  const [loading, setLoading] = useState(false);
  const [micActive, setMicActive] = useState(false);
  const [micStatus, setMicStatus] = useState("Click Start Mic to dictate Telugu/Tamil/Kannada/Malayalam code-mixed speech.");
  const [audioName, setAudioName] = useState("");
  const [audioUrl, setAudioUrl] = useState("");
  const [audioStatus, setAudioStatus] = useState("");
  const [audioTranscribing, setAudioTranscribing] = useState(false);
  const [errorAlert, setErrorAlert] = useState("");
  const [docName, setDocName] = useState("");
  const [docStatus, setDocStatus] = useState("");
  const [docExtracting, setDocExtracting] = useState(false);
  const [imageName, setImageName] = useState("");
  const [imagePreviewUrl, setImagePreviewUrl] = useState("");
  const [imageStatus, setImageStatus] = useState("");
  const [imageExtracting, setImageExtracting] = useState(false);
  const recRef = useRef(null);
  const audioFileRef = useRef(null);
  const imageFileRef = useRef(null);
  const micTranscriptRef = useRef("");
  const micFinalTextRef = useRef("");
  const micSessionTextRef = useRef("");
  const micKeepListeningRef = useRef(false);

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    };
  }, [audioUrl]);

  useEffect(() => {
    return () => {
      micKeepListeningRef.current = false;
      try {
        recRef.current?.stop();
      } catch (_) {}
    };
  }, []);

  const runAnalysis = async (overrideText, overrideMode) => {
    const targetText = (overrideText ?? text).trim();
    if (!targetText) return;
    setErrorAlert("");
    setLoading(true);
    try {
      const res = await analyzePost({
        user_email: user.email,
        text: targetText,
        source_type: overrideMode || inputMode,
        language_hint: langHint,
        backbone,
        save: true,
      });
      setLastResult(res);
      onRecordSaved();
    } catch (err) {
      setErrorAlert(err.message || "Multi-task inference failed.");
    } finally {
      setLoading(false);
    }
  };

  const toggleMic = () => {
    setErrorAlert("");
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      const msg = "Browser Web Speech API unavailable. Please type text or upload an audio file.";
      setMicStatus(msg);
      setErrorAlert(msg);
      return;
    }
    if (micActive) {
      micKeepListeningRef.current = false;
      try {
        recRef.current?.stop();
      } catch (_) {}
      setMicActive(false);
      const finalSpoken = [micFinalTextRef.current, micSessionTextRef.current]
        .filter(Boolean)
        .join(" ")
        .trim() || micTranscriptRef.current.trim();
      if (finalSpoken) {
        setText(finalSpoken);
        setMicStatus("Microphone stopped — running multi-task inference...");
        runAnalysis(finalSpoken, "speech_mic");
      } else {
        setMicStatus("Microphone stopped.");
      }
      return;
    }

    micTranscriptRef.current = "";
    micFinalTextRef.current = "";
    micSessionTextRef.current = "";
    micKeepListeningRef.current = true;

    const bcpMap = { te: "te-IN", ta: "ta-IN", kn: "kn-IN", ml: "ml-IN", hi: "hi-IN" };
    const targetLocale = bcpMap[langHint] || "te-IN";

    const startSession = () => {
      if (!micKeepListeningRef.current) return;
      const rec = new SpeechRec();
      rec.lang = targetLocale;
      rec.continuous = true;
      rec.interimResults = true;

      rec.onresult = (e) => {
        const sessionText = Array.from(e.results)
          .map((r) => r[0].transcript)
          .join(" ")
          .trim();
        micSessionTextRef.current = sessionText;
        const combined = [micFinalTextRef.current, sessionText].filter(Boolean).join(" ").trim();
        micTranscriptRef.current = combined;
        setText(combined);
      };

      rec.onerror = (e) => {
        // Ignore transient silence timeouts so continuous dictation keeps running
        if (e.error === "no-speech" || e.error === "aborted") {
          return;
        }
        micKeepListeningRef.current = false;
        setMicActive(false);
        const msg =
          e.error === "not-allowed" || e.error === "service-not-allowed"
            ? "Microphone permission denied. Please allow browser mic access to dictate speech."
            : `Mic error: ${e.error}`;
        setMicStatus(msg);
        setErrorAlert(msg);
      };

      rec.onend = () => {
        if (micSessionTextRef.current.trim()) {
          micFinalTextRef.current = [micFinalTextRef.current, micSessionTextRef.current.trim()]
            .filter(Boolean)
            .join(" ")
            .trim();
          micSessionTextRef.current = "";
        }
        if (micKeepListeningRef.current) {
          setTimeout(() => {
            try {
              startSession();
            } catch (_) {
              micKeepListeningRef.current = false;
              setMicActive(false);
            }
          }, 150);
          return;
        }
        setMicActive(false);
      };

      recRef.current = rec;
      rec.start();
    };

    try {
      startSession();
      setMicActive(true);
      setMicStatus(`Listening continuously (${targetLocale})... speak freely and click Stop Mic when done.`);
    } catch (err) {
      micKeepListeningRef.current = false;
      setMicActive(false);
      setErrorAlert(err.message || "Could not start microphone.");
    }
  };

  const runAudioExtraction = async (file, targetLang) => {
    if (!file) return;
    setErrorAlert("");
    setAudioTranscribing(true);
    setAudioStatus("Decoding audio & extracting speech/lyrics automatically...");

    try {
      const meta = await extractAudioMetadata(file);
      const cleanDefault = text.trim() === "hey bagunava" || text.trim() === "Ee cinema chala bagundi bro, music super ga undi!";

      if (meta.lyrics) {
        setText(meta.lyrics);
        setAudioStatus(
          `Extracted embedded lyrics${meta.title ? ` from "${meta.title}"` : ""} — running 3-head MTL classification...`
        );
        await runAnalysis(meta.lyrics, "audio_upload");
        return;
      }

      if (cleanDefault) setText("");

      const encoded = await encodeAudioFileToWavBase64(file, null);
      const langLabel = targetLang === "te" ? "Telugu (తెలుగు)" : targetLang === "ta" ? "Tamil (தமிழ்)" : targetLang === "kn" ? "Kannada (ಕನ್ನಡ)" : targetLang === "ml" ? "Malayalam (മലയാളം)" : targetLang === "hi" ? "Hindi (हिन्दी)" : targetLang === "en" ? "English" : "Auto-Detect";
      setAudioStatus(
        `Transcribing full length of ${file.name} (${encoded.duration_sec}s) in ${langLabel}...`
      );
      const res = await transcribeUploadedAudio({
        filename: file.name,
        wav_base64: encoded.wav_base64,
        language_hint: targetLang,
      });

      if (res.transcript && res.transcript.trim()) {
        const extracted = res.transcript.trim();
        setText(extracted);
        setAudioStatus(
          `Extracted via ${res.model} (${res.duration_sec}s, ${res.latency_ms} ms) — 3-head MTL results updated automatically below.`
        );
        await runAnalysis(extracted, "audio_upload");
      } else {
        const noSpeechMsg = `Audio processed (${res.duration_sec}s), but no clear vocals/speech were detected (music-heavy or silent). Try selecting Audio Lang above and click Re-extract Text.`;
        setAudioStatus(noSpeechMsg);
      }
    } catch (err) {
      const errMsg = `Audio extraction failed (${err.message}). Make sure FastAPI backend is running on port 8000.`;
      setAudioStatus(errMsg);
      setErrorAlert(errMsg);
    } finally {
      setAudioTranscribing(false);
    }
  };

  const handleAudioUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    audioFileRef.current = file;
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    const nextUrl = URL.createObjectURL(file);
    setAudioUrl(nextUrl);
    setAudioName(`${file.name} (${(file.size / 1024).toFixed(1)} KB)`);
    await runAudioExtraction(file, langHint);
  };

  const fileToBase64 = (file) =>
    new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const dataUrl = String(reader.result || "");
        resolve(dataUrl.includes(",") ? dataUrl.split(",")[1] : dataUrl);
      };
      reader.onerror = () => reject(new Error("Failed to read file."));
      reader.readAsDataURL(file);
    });

  const handleDocumentUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorAlert("");
    setDocName(`${file.name} (${(file.size / 1024).toFixed(1)} KB)`);
    setDocExtracting(true);
    setDocStatus(`Extracting text from ${file.name}...`);
    try {
      const isPlain = /\.(txt|md|log|csv)$/i.test(file.name);
      if (isPlain) {
        const extracted = (await file.text()).trim();
        if (!extracted) {
          setDocStatus(`No text found inside ${file.name}.`);
          return;
        }
        const clipped = extracted.length > 15000 ? extracted.slice(0, 15000).trim() : extracted;
        setText(clipped);
        setDocStatus(`Loaded ${clipped.length} characters from ${file.name} — 3-head MTL results updated below.`);
        await runAnalysis(clipped, "document_upload");
        return;
      }

      const content_base64 = await fileToBase64(file);
      const res = await extractDocumentText({ filename: file.name, content_base64 });
      if (res.text && res.text.trim()) {
        const extracted = res.text.trim();
        setText(extracted);
        setDocStatus(
          `Extracted ${res.char_count} chars from ${res.pages} page(s) via ${res.method} (${res.latency_ms} ms)${res.truncated ? " [truncated to 15k chars]" : ""} — 3-head MTL updated.`
        );
        await runAnalysis(extracted, "document_upload");
      } else {
        setDocStatus(`No selectable text found in ${file.name}. If it is a scanned PDF, try Image / Meme OCR.`);
      }
    } catch (err) {
      const errMsg = `Document extraction failed (${err.message}). Make sure FastAPI backend is running on port 8000.`;
      setDocStatus(errMsg);
      setErrorAlert(errMsg);
    } finally {
      setDocExtracting(false);
    }
  };

  const runImageOcrExtraction = async (file, targetLang = langHint) => {
    if (!file) return;
    setErrorAlert("");
    setImageExtracting(true);
    const langLabel =
      targetLang === "te"
        ? "Telugu + English"
        : targetLang === "ta"
          ? "Tamil + English"
          : targetLang === "kn"
            ? "Kannada + English"
            : "English (Auto)";
    setImageStatus(`Running OCR (${langLabel}) on ${file.name}...`);
    try {
      const image_base64 = await fileToBase64(file);
      const res = await extractImageOcr({
        filename: file.name,
        image_base64,
        language_hint: targetLang,
      });
      if (res.text && res.text.trim()) {
        const extracted = res.text.trim();
        setText(extracted);
        setImageStatus(
          `Extracted ${res.line_count} text block(s) via ${res.method} [${(res.languages || []).join("+")}] (${res.latency_ms} ms) — 3-head MTL updated.`
        );
        await runAnalysis(extracted, "image_ocr");
      } else {
        setImageStatus(`No readable text detected in ${file.name}. Try a clearer image or select OCR Language above.`);
      }
    } catch (err) {
      const errMsg = `Image OCR failed (${err.message}). Make sure FastAPI backend is running on port 8000.`;
      setImageStatus(errMsg);
      setErrorAlert(errMsg);
    } finally {
      setImageExtracting(false);
    }
  };

  const handleImageUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    imageFileRef.current = file;
    if (imagePreviewUrl) URL.revokeObjectURL(imagePreviewUrl);
    setImagePreviewUrl(URL.createObjectURL(file));
    setImageName(`${file.name} (${(file.size / 1024).toFixed(1)} KB)`);
    await runImageOcrExtraction(file, langHint);
  };

  const maxAttn = lastResult?.token_attentions?.length
    ? Math.max(...lastResult.token_attentions.map((t) => t.weight), 0.01)
    : 1;

  return (
    <div className="space-y-5">
      {/* Studio Input Card */}
      <div className="relative overflow-hidden bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-5 shadow-sm">
        <div className="absolute inset-x-0 top-0 h-1 bg-gradient-to-r from-indigo-500 via-violet-500 to-cyan-400" />
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 mb-5 pt-1">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-600 via-violet-600 to-cyan-500 text-white flex items-center justify-center shadow-md shadow-indigo-500/25 shrink-0">
              <SparklesIcon className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-lg font-extrabold tracking-tight text-slate-900 dark:text-white">
                Multimodal Code-Mixed{" "}
                <span className="bg-gradient-to-r from-indigo-600 via-violet-600 to-cyan-500 dark:from-indigo-400 dark:via-violet-400 dark:to-cyan-400 bg-clip-text text-transparent">
                  Analysis Studio
                </span>
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                8-Stage Indic Preprocessing • Shared-Encoder Multi-Task Inference • 5 Languages
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2 flex-wrap">
            <select
              value={langHint}
              onChange={(e) => setLangHint(e.target.value)}
              className="px-3 py-2 rounded-xl border border-slate-200 dark:border-slate-700 hover:border-indigo-400 dark:hover:border-indigo-500 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 bg-slate-50 dark:bg-slate-800 text-xs font-semibold text-slate-700 dark:text-slate-200 outline-none transition cursor-pointer"
            >
              <option value="auto">Auto-Detect Language</option>
              <option value="te">Telugu (తెలుగు)</option>
              <option value="ta">Tamil (தமிழ்)</option>
              <option value="kn">Kannada (ಕನ್ನಡ)</option>
              <option value="ml">Malayalam (മലയാളം)</option>
              <option value="hi">Hindi (हिन्दी)</option>
            </select>
            <select
              value={backbone}
              onChange={(e) => setBackbone(e.target.value)}
              className="px-3 py-2 rounded-xl border border-slate-200 dark:border-slate-700 hover:border-indigo-400 dark:hover:border-indigo-500 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 bg-slate-50 dark:bg-slate-800 text-xs font-semibold text-slate-700 dark:text-slate-200 outline-none transition cursor-pointer"
            >
              <option value="muril">Backbone: MuRIL (Primary)</option>
              <option value="indicbert">Backbone: IndicBERT</option>
              <option value="xlmr">Backbone: XLM-RoBERTa</option>
            </select>
          </div>
        </div>

        {/* 5 Input Mode Pills */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5 mb-4">
          {[
            { id: "text", title: "Direct Text", sub: "Native or Romanized", Icon: TextDocIcon, grad: "from-indigo-500 to-violet-600", activeCls: "bg-indigo-50/80 dark:bg-indigo-500/15 border-indigo-500 shadow-indigo-500/15" },
            { id: "speech_mic", title: "Speech-to-Text", sub: "Live Voice Mic", Icon: MicIcon, grad: "from-violet-500 to-fuchsia-600", activeCls: "bg-violet-50/80 dark:bg-violet-500/15 border-violet-500 shadow-violet-500/15" },
            { id: "audio_upload", title: "Audio Upload", sub: "WAV / MP3 / WebM", Icon: AudioIcon, grad: "from-cyan-500 to-blue-600", activeCls: "bg-cyan-50/80 dark:bg-cyan-500/15 border-cyan-500 shadow-cyan-500/15" },
            { id: "document_upload", title: "Document", sub: "PDF / TXT / MD", Icon: DocumentIcon, grad: "from-emerald-500 to-teal-600", activeCls: "bg-emerald-50/80 dark:bg-emerald-500/15 border-emerald-500 shadow-emerald-500/15" },
            { id: "image_ocr", title: "Image / OCR", sub: "PNG / JPG / Meme", Icon: ImageIcon, grad: "from-amber-500 to-rose-500", activeCls: "bg-amber-50/80 dark:bg-amber-500/15 border-amber-500 shadow-amber-500/15" },
          ].map(({ id, title, sub, Icon, grad, activeCls }) => {
            const active = inputMode === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setInputMode(id)}
                className={`group flex items-center gap-2.5 p-3 rounded-xl border text-left transition-all duration-200 cursor-pointer hover:-translate-y-0.5 ${
                  active
                    ? `${activeCls} text-slate-900 dark:text-white shadow-md ring-1 ring-inset ring-white/20`
                    : "bg-slate-50/80 dark:bg-slate-800/60 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 hover:bg-white dark:hover:bg-slate-800 hover:border-indigo-300 dark:hover:border-indigo-500/50 hover:shadow-sm"
                }`}
              >
                <span
                  className={`w-8 h-8 rounded-lg flex items-center justify-center shrink-0 transition ${
                    active
                      ? `bg-gradient-to-br ${grad} text-white shadow-sm`
                      : "bg-slate-200/70 dark:bg-slate-700/80 text-slate-600 dark:text-slate-300 group-hover:scale-105"
                  }`}
                >
                  <Icon className="w-4 h-4" />
                </span>
                <div className="min-w-0">
                  <div className="text-xs font-bold truncate">{title}</div>
                  <div className="text-[11px] text-slate-500 dark:text-slate-400 truncate">{sub}</div>
                </div>
              </button>
            );
          })}
        </div>

        {inputMode === "speech_mic" && (
          <div className="mb-3 p-3 rounded-xl bg-indigo-50/50 dark:bg-indigo-500/15 border border-indigo-200 dark:border-indigo-500/30 flex items-center gap-3 flex-wrap">
            <button
              type="button"
              onClick={toggleMic}
              className="px-3.5 py-1.5 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 text-white text-xs font-bold cursor-pointer"
            >
              {micActive ? "⏹ Stop Mic" : "🎙 Start Mic"}
            </button>
            <span className="text-xs text-slate-600 dark:text-slate-300">{micStatus}</span>
          </div>
        )}

        {inputMode === "audio_upload" && (
          <div className="mb-3 p-4 rounded-2xl bg-indigo-50/60 dark:bg-indigo-950/30 border-2 border-dashed border-indigo-400/80 dark:border-indigo-500/60 shadow-sm shadow-indigo-500/10 space-y-3 transition">
            <div className="flex items-center justify-between gap-3 flex-wrap">
              <div className="flex items-center gap-3 flex-wrap">
                <input
                  type="file"
                  accept=".mp3,.wav,.webm,.m4a,.ogg,audio/*"
                  onChange={handleAudioUpload}
                  className="text-xs font-medium text-slate-700 dark:text-slate-200 cursor-pointer file:mr-3 file:px-4 file:py-2 file:rounded-xl file:border-0 file:text-xs file:font-bold file:bg-gradient-to-r file:from-indigo-600 file:to-violet-600 file:text-white file:shadow-md file:shadow-indigo-500/30 hover:file:from-indigo-500 hover:file:to-violet-500 file:cursor-pointer file:transition focus:outline-none focus:ring-2 focus:ring-indigo-500/50 rounded-xl"
                />
                <span className="text-xs font-medium text-slate-600 dark:text-slate-300">
                  {audioName ? `Loaded: ${audioName}` : "Upload Telugu/Tamil/Kannada/Malayalam/English audio to extract lyrics automatically."}
                </span>
              </div>
              <div className="flex items-center gap-2 flex-wrap">
                <select
                  value={langHint}
                  onChange={(e) => {
                    const nextLang = e.target.value;
                    setLangHint(nextLang);
                    if (audioFileRef.current) {
                      runAudioExtraction(audioFileRef.current, nextLang);
                    }
                  }}
                  className="px-2.5 py-1 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-xs font-semibold text-slate-700 dark:text-slate-200 outline-none"
                >
                  <option value="auto">Audio Lang: Auto-Detect</option>
                  <option value="te">Audio Lang: Telugu (తెలుగు)</option>
                  <option value="ta">Audio Lang: Tamil (தமிழ்)</option>
                  <option value="kn">Audio Lang: Kannada (ಕನ್ನಡ)</option>
                  <option value="ml">Audio Lang: Malayalam (മലയാളം)</option>
                  <option value="hi">Audio Lang: Hindi (हिन्दी)</option>
                  <option value="en">Audio Lang: English</option>
                </select>
                {audioFileRef.current && (
                  <button
                    type="button"
                    disabled={audioTranscribing}
                    onClick={() => runAudioExtraction(audioFileRef.current, langHint)}
                    className="px-3 py-1 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-bold cursor-pointer disabled:opacity-50"
                  >
                    {audioTranscribing ? "Extracting..." : "↻ Re-extract Text"}
                  </button>
                )}
              </div>
            </div>
            {audioUrl && (
              <audio controls src={audioUrl} className="w-full h-9" />
            )}
            {audioStatus && (
              <div className="flex items-center gap-2 text-xs text-indigo-700 dark:text-indigo-300 font-medium">
                {audioTranscribing && <SpinnerIcon className="w-3.5 h-3.5 shrink-0" />}
                <span>{audioStatus}</span>
              </div>
            )}
          </div>
        )}

        {inputMode === "document_upload" && (
          <div className="mb-3 p-4 rounded-2xl bg-indigo-50/60 dark:bg-indigo-950/30 border-2 border-dashed border-indigo-400/80 dark:border-indigo-500/60 shadow-sm shadow-indigo-500/10 space-y-2.5 transition">
            <div className="flex items-center gap-3 flex-wrap">
              <input
                type="file"
                accept=".pdf,.txt,.md,.log,.csv,application/pdf,text/plain"
                onChange={handleDocumentUpload}
                className="text-xs font-medium text-slate-700 dark:text-slate-200 cursor-pointer file:mr-3 file:px-4 file:py-2 file:rounded-xl file:border-0 file:text-xs file:font-bold file:bg-gradient-to-r file:from-indigo-600 file:to-violet-600 file:text-white file:shadow-md file:shadow-indigo-500/30 hover:file:from-indigo-500 hover:file:to-violet-500 file:cursor-pointer file:transition focus:outline-none focus:ring-2 focus:ring-indigo-500/50 rounded-xl"
              />
              <span className="text-xs font-medium text-slate-600 dark:text-slate-300">
                {docName ? `Loaded: ${docName}` : "Upload a .PDF, .TXT, or .MD file to extract text & analyze automatically."}
              </span>
            </div>
            {docStatus && (
              <div className="flex items-center gap-2 text-xs text-indigo-700 dark:text-indigo-300 font-medium">
                {docExtracting && <SpinnerIcon className="w-3.5 h-3.5 shrink-0" />}
                <span>{docStatus}</span>
              </div>
            )}
          </div>
        )}

        {inputMode === "image_ocr" && (
          <div className="mb-3 p-4 rounded-2xl bg-indigo-50/60 dark:bg-indigo-950/30 border-2 border-dashed border-indigo-400/80 dark:border-indigo-500/60 shadow-sm shadow-indigo-500/10 space-y-3 transition">
            <div className="flex items-center justify-between gap-3 flex-wrap">
              <div className="flex items-center gap-3 flex-wrap">
                <input
                  type="file"
                  accept=".png,.jpg,.jpeg,.webp,.bmp,image/*"
                  onChange={handleImageUpload}
                  className="text-xs font-medium text-slate-700 dark:text-slate-200 cursor-pointer file:mr-3 file:px-4 file:py-2 file:rounded-xl file:border-0 file:text-xs file:font-bold file:bg-gradient-to-r file:from-indigo-600 file:to-violet-600 file:text-white file:shadow-md file:shadow-indigo-500/30 hover:file:from-indigo-500 hover:file:to-violet-500 file:cursor-pointer file:transition focus:outline-none focus:ring-2 focus:ring-indigo-500/50 rounded-xl"
                />
                <span className="text-xs font-medium text-slate-600 dark:text-slate-300">
                  {imageName ? `Loaded: ${imageName}` : "Upload a screenshot or meme image to extract text via OCR & analyze automatically."}
                </span>
              </div>
              <div className="flex items-center gap-2 flex-wrap">
                <select
                  value={langHint}
                  onChange={(e) => {
                    const nextLang = e.target.value;
                    setLangHint(nextLang);
                    if (imageFileRef.current) {
                      runImageOcrExtraction(imageFileRef.current, nextLang);
                    }
                  }}
                  className="px-2.5 py-1 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-xs font-semibold text-slate-700 dark:text-slate-200 outline-none"
                >
                  <option value="auto">OCR Lang: English / Auto</option>
                  <option value="te">OCR Lang: Telugu + English</option>
                  <option value="ta">OCR Lang: Tamil + English</option>
                  <option value="kn">OCR Lang: Kannada + English</option>
                  <option value="ml">OCR Lang: Malayalam + English</option>
                  <option value="hi">OCR Lang: Hindi + English</option>
                </select>
                {imageFileRef.current && (
                  <button
                    type="button"
                    disabled={imageExtracting}
                    onClick={() => runImageOcrExtraction(imageFileRef.current, langHint)}
                    className="px-3 py-1 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-bold cursor-pointer disabled:opacity-50"
                  >
                    {imageExtracting ? "Reading..." : "↻ Re-run OCR"}
                  </button>
                )}
              </div>
            </div>
            {imagePreviewUrl && (
              <div className="flex items-center gap-3 p-2 rounded-xl bg-white/80 dark:bg-slate-900/60 border border-indigo-200/70 dark:border-indigo-500/30 w-fit">
                <img
                  src={imagePreviewUrl}
                  alt="Uploaded preview"
                  className="max-h-28 max-w-[260px] rounded-lg object-contain border border-slate-200 dark:border-slate-700"
                />
              </div>
            )}
            {imageStatus && (
              <div className="flex items-center gap-2 text-xs text-indigo-700 dark:text-indigo-300 font-medium">
                {imageExtracting && <SpinnerIcon className="w-3.5 h-3.5 shrink-0" />}
                <span>{imageStatus}</span>
              </div>
            )}
          </div>
        )}

        {errorAlert && (
          <div className="mb-3 p-3 rounded-xl bg-rose-50 dark:bg-rose-500/15 border border-rose-200 dark:border-rose-500/30 text-xs font-semibold text-rose-700 dark:text-rose-300 flex items-center justify-between gap-2">
            <span>⚠ {errorAlert}</span>
            <button
              type="button"
              onClick={() => setErrorAlert("")}
              className="text-rose-500 hover:text-rose-700 dark:hover:text-rose-200 font-bold cursor-pointer"
            >
              ✕
            </button>
          </div>
        )}

        <textarea
          rows={4}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Enter Telugu, Tamil, Kannada, Malayalam, or Hindi code-mixed post... e.g., hey bagunava"
          className="w-full rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950/70 p-3.5 text-sm text-slate-900 dark:text-slate-100 outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100 dark:focus:ring-indigo-500/20"
        />

        <div className="flex items-center justify-between gap-3 mt-3 flex-wrap">
          <span className="text-xs text-slate-500 dark:text-slate-400">
            Preserves authentic code-mixed lexical markers &amp; handles native + Romanized scripts.
          </span>
          <button
            type="button"
            disabled={loading || audioTranscribing || !text.trim()}
            onClick={() => runAnalysis()}
            className="vs-btn-glow px-5 py-2.5 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 text-white text-xs font-bold shadow-md shadow-indigo-500/25 inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
          >
            {audioTranscribing || loading ? (
              <SpinnerIcon className="w-4 h-4" />
            ) : (
              <SparklesIcon className="w-4 h-4" />
            )}
            <span>{audioTranscribing ? "Extracting Audio Text..." : loading ? "Analyzing..." : "Analyze Multi-Task NLP"}</span>
          </button>
        </div>
      </div>

      {/* Results Section */}
      {lastResult && (
        <div key={lastResult.id || lastResult.created_at_ms} className="vs-fade-in space-y-4">
          <div className="rounded-2xl bg-indigo-50/70 dark:bg-indigo-500/15 border border-indigo-200 dark:border-indigo-500/30 px-4 py-2.5 flex items-center justify-between gap-3 flex-wrap">
            <div className="text-xs text-slate-700 dark:text-slate-200">
              <strong className="text-slate-900 dark:text-white">Multi-Task Inference Report Ready</strong> • Includes Original Text, Transliteration, 3-Head Probabilities &amp; Attention Heatmap
            </div>
            <button
              type="button"
              onClick={() => exportAcademicReport(lastResult)}
              className="px-3.5 py-2 rounded-xl bg-slate-900 dark:bg-indigo-600 hover:opacity-90 text-white text-xs font-bold inline-flex items-center gap-1.5 cursor-pointer"
            >
              <PrintIcon className="w-3.5 h-3.5" />
              <span>Export Academic Report (PDF / Print)</span>
            </button>
          </div>

          {/* 3 Task Head Cards */}
          {(() => {
            const sentPcts = normalizePercentages(lastResult.sentiment_probs || {});
            const offPcts = normalizePercentages({
              "Not Offensive": 1 - lastResult.offensive_prob,
              Offensive: lastResult.offensive_prob,
            });
            const emoPcts = normalizePercentages(lastResult.emotion_probs || {});
            const headAScore = sentPcts[lastResult.sentiment_label] ?? (lastResult.sentiment_conf * 100).toFixed(1);
            const headBScore = offPcts[lastResult.offensive_label] ?? ((lastResult.offensive_label === "Offensive" ? lastResult.offensive_prob : 1 - lastResult.offensive_prob) * 100).toFixed(1);
            const headCScore = emoPcts[lastResult.emotion_label] ?? (lastResult.emotion_conf * 100).toFixed(1);

            return (
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                {/* Head A */}
                <div className="vs-card-hover bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-4 shadow-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-bold text-slate-500 dark:text-slate-400 uppercase">HEAD A • SENTIMENT (4-CLASS)</span>
                    <span className={`px-2 py-0.5 rounded-full text-xs font-bold ${confidenceBadgeClass(headAScore)}`}>
                      {headAScore}%
                    </span>
                  </div>
                  <div className={`text-2xl font-extrabold mt-1 mb-3 ${SENT_TEXT_COLORS[lastResult.sentiment_label] || "text-emerald-600"}`}>
                    {SENTIMENT_EMOJIS[lastResult.sentiment_label] ? `${SENTIMENT_EMOJIS[lastResult.sentiment_label]} ` : ""}{lastResult.sentiment_label}
                  </div>
                  <div className="space-y-2">
                    {Object.entries(lastResult.sentiment_probs || {}).map(([lbl, prob]) => {
                      const pct = sentPcts[lbl] ?? (prob * 100).toFixed(1);
                      return (
                        <div key={lbl}>
                          <div className="flex justify-between text-xs font-semibold text-slate-700 dark:text-slate-200 mb-0.5">
                            <span>{SENTIMENT_EMOJIS[lbl] ? `${SENTIMENT_EMOJIS[lbl]} ` : ""}{lbl}</span>
                            <span>{pct}%</span>
                          </div>
                          <div className="h-1.5 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
                            <div
                              className={`vs-bar-animate h-full rounded-full ${SENT_COLORS[lbl] || "bg-slate-500"}`}
                              style={{ width: `${Math.min(100, Number(pct))}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Head B */}
                <div className="vs-card-hover bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-4 shadow-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-bold text-slate-500 dark:text-slate-400 uppercase">HEAD B • OFFENSIVE (SIGMOID)</span>
                    <span className={`px-2 py-0.5 rounded-full text-xs font-bold ${confidenceBadgeClass(headBScore)}`}>
                      {headBScore}%
                    </span>
                  </div>
                  <div
                    className={`text-2xl font-extrabold mt-1 ${
                      lastResult.offensive_label === "Offensive" ? "text-rose-600 dark:text-rose-400" : "text-emerald-600 dark:text-emerald-400"
                    }`}
                  >
                    {OFFENSIVE_EMOJIS[lastResult.offensive_label] ? `${OFFENSIVE_EMOJIS[lastResult.offensive_label]} ` : ""}{lastResult.offensive_label}
                  </div>
                  <div className="text-xs text-slate-500 dark:text-slate-400 mb-3">
                    Raw Sigmoid Offensive Score: <b>{lastResult.offensive_prob.toFixed(4)}</b>
                  </div>
                  <div className="space-y-2">
                    {[
                      ["Not Offensive", 1 - lastResult.offensive_prob, "bg-emerald-500"],
                      ["Offensive", lastResult.offensive_prob, "bg-rose-500"],
                    ].map(([lbl, prob, cls]) => {
                      const pct = offPcts[lbl] ?? (prob * 100).toFixed(1);
                      return (
                        <div key={lbl}>
                          <div className="flex justify-between text-xs font-semibold text-slate-700 dark:text-slate-200 mb-0.5">
                            <span>{OFFENSIVE_EMOJIS[lbl] ? `${OFFENSIVE_EMOJIS[lbl]} ` : ""}{lbl}</span>
                            <span>{pct}%</span>
                          </div>
                          <div className="h-1.5 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
                            <div className={`vs-bar-animate h-full rounded-full ${cls}`} style={{ width: `${Math.min(100, Number(pct))}%` }} />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Head C */}
                <div className="vs-card-hover bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-4 shadow-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-bold text-slate-500 dark:text-slate-400 uppercase">HEAD C • EMOTION (6-CLASS)</span>
                    <span className={`px-2 py-0.5 rounded-full text-xs font-bold ${confidenceBadgeClass(headCScore)}`}>
                      {headCScore}%
                    </span>
                  </div>
                  <div className={`text-2xl font-extrabold mt-1 mb-3 ${EMO_TEXT_COLORS[lastResult.emotion_label] || "text-emerald-600"}`}>
                    {EMOTION_EMOJIS[lastResult.emotion_label] ? `${EMOTION_EMOJIS[lastResult.emotion_label]} ` : ""}{lastResult.emotion_label}
                  </div>
                  <div className="space-y-1.5">
                    {Object.entries(lastResult.emotion_probs || {}).map(([lbl, prob]) => {
                      const pct = emoPcts[lbl] ?? (prob * 100).toFixed(1);
                      return (
                        <div key={lbl}>
                          <div className="flex justify-between text-xs font-semibold text-slate-700 dark:text-slate-200 mb-0.5">
                            <span>{EMOTION_EMOJIS[lbl] ? `${EMOTION_EMOJIS[lbl]} ` : ""}{lbl}</span>
                            <span>{pct}%</span>
                          </div>
                          <div className="h-1.5 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
                            <div
                              className={`vs-bar-animate h-full rounded-full ${EMO_COLORS[lbl] || "bg-indigo-500"}`}
                              style={{ width: `${Math.min(100, Number(pct))}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            );
          })()}

          {/* 8-Stage Trace & Attention Heatmap */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-4 shadow-xs space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="font-bold text-sm text-slate-900 dark:text-white">⇄ 8-Stage NLP Preprocessing Trace</h3>
                <span className="text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                  Latency: {lastResult.latency_ms} ms
                </span>
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                <div className="p-2.5 rounded-xl bg-slate-50 dark:bg-slate-800 border border-slate-200 dark:border-slate-700">
                  <div className="text-[11px] text-slate-500 dark:text-slate-400">Detected Language</div>
                  <div className="text-xs font-bold text-slate-900 dark:text-white mt-0.5">
                    {LANGUAGE_LABELS[lastResult.detected_language] || lastResult.detected_language}
                  </div>
                </div>
                <div className="p-2.5 rounded-xl bg-slate-50 dark:bg-slate-800 border border-slate-200 dark:border-slate-700">
                  <div className="text-[11px] text-slate-500 dark:text-slate-400">Script Composition</div>
                  <div className="text-xs font-bold text-slate-900 dark:text-white mt-0.5 uppercase">
                    {lastResult.detected_script}
                  </div>
                </div>
              </div>
              <div className="p-2.5 rounded-xl bg-slate-50 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-xs">
                <div className="text-[11px] text-slate-500 dark:text-slate-400 mb-0.5">Original Input</div>
                <div className="font-medium text-slate-800 dark:text-slate-100">{lastResult.original_text}</div>
              </div>
              <div className="p-2.5 rounded-xl bg-indigo-50/60 dark:bg-indigo-500/15 border border-indigo-200 dark:border-indigo-500/30 text-xs">
                <div className="text-[11px] text-indigo-600 dark:text-indigo-300 font-semibold mb-0.5">
                  Transliterated / Normalized Text
                </div>
                <div className="font-medium text-slate-900 dark:text-white">{lastResult.normalized_text}</div>
              </div>
            </div>

            <div className="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-4 shadow-xs">
              <div className="flex items-center justify-between mb-2">
                <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                  ▤ Subword Token Attention Heatmap (MuRIL WordPiece)
                </h3>
                <span className="text-[11px] font-bold text-slate-500 dark:text-slate-400">Max_Len=128</span>
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400 mb-3">
                Darker indigo highlights indicate higher relative self-attention salience during shared encoder pooling:
              </p>
              <div className="flex flex-wrap gap-2 p-3 rounded-xl bg-slate-50 dark:bg-slate-800/80 border border-slate-200 dark:border-slate-700">
                {(lastResult.token_attentions || []).map((t, i) => {
                  const norm = Math.min(1, t.weight / maxAttn);
                  const alpha = (0.14 + norm * 0.72).toFixed(2);
                  const dark = norm > 0.48;
                  return (
                    <span
                      key={`${t.token}-${i}`}
                      className={`inline-flex flex-col items-center px-2.5 py-1 rounded-lg border border-indigo-200 dark:border-indigo-500/35 font-mono text-xs font-bold ${
                        dark ? "text-white" : "text-indigo-950 dark:text-indigo-100"
                      }`}
                      style={{
                        backgroundColor: `rgba(91, 77, 246, ${alpha})`,
                      }}
                    >
                      <span>{t.token}</span>
                      <span className="text-[10px] opacity-85">{t.weight.toFixed(2)}</span>
                    </span>
                  );
                })}
              </div>
              <p className="text-[11px] text-slate-400 mt-3">
                Methodological note: Token salience weights represent normalized last-layer multi-head self-attention pooling over subword WordPiece units.
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
