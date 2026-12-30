import React, { useState } from "react";
import { DRAVIDIAN_SAMPLES, EMOTION_EMOJIS, OFFENSIVE_EMOJIS, SENTIMENT_EMOJIS, updateUserName } from "../utils/nlpClient.js";
import { OverviewIcon, SparklesIcon } from "./Icons.jsx";

export default function OverviewTab({ user, onUserUpdated, records, onLaunchStudio, onRunSample, onOpenHistory }) {
  const [editing, setEditing] = useState(false);
  const [draftName, setDraftName] = useState(user?.name || "");

  const total = records.length;
  const sentCounts = records.reduce((acc, r) => {
    acc[r.sentiment_label] = (acc[r.sentiment_label] || 0) + 1;
    return acc;
  }, {});
  const dominantSent =
    Object.entries(sentCounts).sort((a, b) => b[1] - a[1])[0]?.[0] || "—";

  const offCount = records.filter((r) => r.offensive_label === "Offensive").length;
  const offRate = total ? ((offCount / total) * 100).toFixed(1) : "0.0";

  const langCounts = records.reduce(
    (acc, r) => {
      acc[r.detected_language] = (acc[r.detected_language] || 0) + 1;
      return acc;
    },
    { te: 0, ta: 0, kn: 0, ml: 0 }
  );

  const saveName = async () => {
    if (!draftName.trim()) return;
    const res = await updateUserName({ email: user.email, full_name: draftName.trim() });
    onUserUpdated({ ...user, name: res.user.name });
    setEditing(false);
  };

  return (
    <div className="space-y-5">
      {/* Dark Indigo-Slate Hero Banner */}
      <div className="rounded-3xl bg-gradient-to-r from-[#0b1229] via-[#1b1f4f] to-[#0e3f54] text-white p-7 shadow-xl flex flex-col md:flex-row items-start md:items-center justify-between gap-5">
        <div className="space-y-2.5 max-w-2xl">
          <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-cyan-500/15 border border-cyan-400/30 text-cyan-300 text-xs font-semibold">
            <OverviewIcon className="w-3.5 h-3.5" />
            <span>Shared-Encoder Multi-Task Transformer Architecture</span>
          </div>

          <div className="flex items-center gap-3 flex-wrap">
            {editing ? (
              <div className="flex items-center gap-2">
                <input
                  value={draftName}
                  onChange={(e) => setDraftName(e.target.value)}
                  className="px-3 py-1.5 rounded-xl bg-slate-900/90 border border-indigo-400 text-white text-lg font-bold outline-none"
                />
                <button
                  type="button"
                  onClick={saveName}
                  className="px-3 py-1.5 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-xs font-bold text-slate-950 cursor-pointer"
                >
                  Save
                </button>
                <button
                  type="button"
                  onClick={() => setEditing(false)}
                  className="px-2.5 py-1.5 rounded-xl bg-white/10 text-xs font-semibold cursor-pointer"
                >
                  Cancel
                </button>
              </div>
            ) : (
              <>
                <h1 className="text-3xl font-extrabold tracking-tight">
                  Welcome back, {user?.name}
                </h1>
                <button
                  type="button"
                  onClick={() => {
                    setDraftName(user?.name || "");
                    setEditing(true);
                  }}
                  className="px-2.5 py-1 rounded-lg bg-white/10 hover:bg-white/20 border border-white/20 text-xs font-semibold text-slate-200 cursor-pointer"
                >
                  Edit Name
                </button>
              </>
            )}
          </div>

          <p className="text-sm text-slate-300 leading-relaxed">
            Simultaneously classify <strong className="text-white">Sentiment</strong>,{" "}
            <strong className="text-white">Offensive Content</strong>, and{" "}
            <strong className="text-white">6-Class Emotions</strong> across Telugu, Tamil, Kannada,
            Malayalam, and Hindi code-mixed social media posts.
          </p>
        </div>

        <button
          type="button"
          onClick={onLaunchStudio}
          className="vs-btn-glow px-5 py-3 rounded-2xl bg-gradient-to-r from-cyan-500 via-blue-500 to-indigo-500 text-white font-bold text-sm shadow-lg shadow-cyan-500/25 inline-flex items-center gap-2 shrink-0 cursor-pointer"
        >
          <SparklesIcon className="w-4 h-4" />
          <span>Launch Multimodal Studio →</span>
        </button>
      </div>

      {/* 4 Colorful Top-Bordered KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="vs-card-hover bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 border-t-4 border-t-indigo-500 p-4 shadow-xs">
          <div className="text-[11px] font-bold tracking-wider text-slate-500 dark:text-slate-400 uppercase">
            TOTAL USER ANALYSES
          </div>
          <div className="text-3xl font-extrabold text-slate-900 dark:text-white mt-1.5">{total}</div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">Recorded in your SQLite store</div>
        </div>

        <div className="vs-card-hover bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 border-t-4 border-t-emerald-500 p-4 shadow-xs">
          <div className="text-[11px] font-bold tracking-wider text-slate-500 dark:text-slate-400 uppercase">
            DOMINANT SENTIMENT
          </div>
          <div className="text-2xl font-extrabold text-emerald-600 dark:text-emerald-400 mt-1.5">{dominantSent}</div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">Computed across all analysed posts</div>
        </div>

        <div className="vs-card-hover bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 border-t-4 border-t-rose-500 p-4 shadow-xs">
          <div className="text-[11px] font-bold tracking-wider text-slate-500 dark:text-slate-400 uppercase">
            OFFENSIVE CONTENT RATE
          </div>
          <div className="text-3xl font-extrabold text-rose-600 dark:text-rose-400 mt-1.5">{offRate}%</div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">Binary head threshold (p ≥ 0.50)</div>
        </div>

        <div className="vs-card-hover bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 border-t-4 border-t-amber-500 p-4 shadow-xs">
          <div className="text-[11px] font-bold tracking-wider text-slate-500 dark:text-slate-400 uppercase">
            DRAVIDIAN COVERAGE
          </div>
          <div className="flex flex-wrap gap-1.5 mt-2">
            <span className="px-2 py-0.5 rounded-md bg-indigo-50 dark:bg-indigo-500/20 text-indigo-700 dark:text-indigo-300 text-xs font-bold">
              తెలుగు: {langCounts.te || 0}
            </span>
            <span className="px-2 py-0.5 rounded-md bg-cyan-50 dark:bg-cyan-500/20 text-cyan-700 dark:text-cyan-300 text-xs font-bold">
              தமிழ்: {langCounts.ta || 0}
            </span>
            <span className="px-2 py-0.5 rounded-md bg-amber-50 dark:bg-amber-500/20 text-amber-700 dark:text-amber-300 text-xs font-bold">
              ಕನ್ನಡ: {langCounts.kn || 0}
            </span>
            <span className="px-2 py-0.5 rounded-md bg-pink-50 dark:bg-pink-500/20 text-pink-700 dark:text-pink-300 text-xs font-bold">
              മലയാളം: {langCounts.ml || 0}
            </span>
            <span className="px-2 py-0.5 rounded-md bg-emerald-50 dark:bg-emerald-500/20 text-emerald-700 dark:text-emerald-300 text-xs font-bold">
              हिन्दी: {langCounts.hi || 0}
            </span>
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1.5">Native &amp; Romanized script detection</div>
        </div>
      </div>

      {/* Bottom Split */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-5 shadow-xs">
          <div className="flex items-center justify-between mb-3">
            <h3 className="font-bold text-slate-900 dark:text-white">↺ Recent Analyses</h3>
            {records.length > 0 && (
              <button
                type="button"
                onClick={onOpenHistory}
                className="text-xs font-bold text-indigo-600 dark:text-indigo-400 hover:underline cursor-pointer"
              >
                View All →
              </button>
            )}
          </div>

          {records.length === 0 ? (
            <div className="border border-dashed border-slate-200 dark:border-slate-700 rounded-2xl bg-slate-50/70 dark:bg-slate-800/40 py-10 px-6 text-center">
              <div className="w-10 h-10 rounded-full bg-indigo-50 dark:bg-indigo-500/20 text-indigo-600 dark:text-indigo-300 flex items-center justify-center mx-auto mb-2.5">
                <SparklesIcon className="w-5 h-5" />
              </div>
              <div className="font-bold text-slate-800 dark:text-slate-100 text-sm">No analyses recorded yet</div>
              <p className="text-xs text-slate-500 dark:text-slate-400 max-w-sm mx-auto mt-1 mb-4">
                Analyze a Dravidian code-mixed post via text, microphone voice input, or audio file upload to populate your live metrics.
              </p>
              <button
                type="button"
                onClick={onLaunchStudio}
                className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-bold cursor-pointer"
              >
                Analyze First Post
              </button>
            </div>
          ) : (
            <div className="space-y-2.5">
              {records.slice(0, 4).map((r) => (
                <div
                  key={r.id}
                  onClick={onOpenHistory}
                  className="p-3.5 rounded-xl bg-slate-50 dark:bg-slate-800/60 hover:bg-indigo-50/40 dark:hover:bg-indigo-500/10 border border-slate-200 dark:border-slate-700 transition cursor-pointer"
                >
                  <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400 mb-1">
                    <span className="px-2 py-0.5 rounded-md bg-indigo-50 dark:bg-indigo-500/20 text-indigo-700 dark:text-indigo-300 font-bold uppercase">
                      {r.detected_language} • {r.detected_script}
                    </span>
                    <span>{new Date(r.created_at_ms).toLocaleString()}</span>
                  </div>
                  <div className="text-sm font-semibold text-slate-900 dark:text-white line-clamp-1">{r.original_text}</div>
                  <div className="flex flex-wrap gap-1.5 mt-2">
                    <span className="px-2 py-0.5 rounded-md bg-emerald-50 dark:bg-emerald-500/20 text-emerald-700 dark:text-emerald-300 text-xs font-semibold">
                      Sentiment: {SENTIMENT_EMOJIS[r.sentiment_label] ? `${SENTIMENT_EMOJIS[r.sentiment_label]} ` : ""}{r.sentiment_label} ({Math.round(r.sentiment_conf * 100)}%)
                    </span>
                    <span className="px-2 py-0.5 rounded-md bg-slate-200/70 dark:bg-slate-700 text-slate-700 dark:text-slate-200 text-xs font-semibold">
                      {OFFENSIVE_EMOJIS[r.offensive_label] ? `${OFFENSIVE_EMOJIS[r.offensive_label]} ` : ""}{r.offensive_label}
                    </span>
                    <span className="px-2 py-0.5 rounded-md bg-amber-50 dark:bg-amber-500/20 text-amber-700 dark:text-amber-300 text-xs font-semibold">
                      Emotion: {EMOTION_EMOJIS[r.emotion_label] ? `${EMOTION_EMOJIS[r.emotion_label]} ` : ""}{r.emotion_label}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="lg:col-span-5 bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-5 shadow-xs">
          <h3 className="font-bold text-slate-900 dark:text-white mb-1">🌐 Dravidian Code-Mix Samples</h3>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-3">
            Click any sample sentence to test it immediately in the studio:
          </p>
          <div className="space-y-2.5">
            {DRAVIDIAN_SAMPLES.map((sample) => (
              <button
                key={sample.lang}
                type="button"
                onClick={() => onRunSample(sample)}
                className="w-full text-left p-3 rounded-xl bg-slate-50 dark:bg-slate-800/70 hover:bg-white dark:hover:bg-slate-800 border border-slate-200 dark:border-slate-700 hover:border-indigo-300 dark:hover:border-indigo-500 hover:shadow-xs transition cursor-pointer"
              >
                <div className="flex items-center justify-between text-xs mb-1">
                  <span className="font-bold text-indigo-600 dark:text-indigo-400">{sample.label}</span>
                  <span className="text-slate-400">{sample.tag}</span>
                </div>
                <div className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed">{sample.text}</div>
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
