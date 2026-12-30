import React, { useMemo, useState } from "react";
import { clearUserAnalyses, deleteAnalysisById, EMOTION_EMOJIS, exportAcademicReport, OFFENSIVE_EMOJIS, SENTIMENT_EMOJIS } from "../utils/nlpClient.js";
import { EyeIcon, PrintIcon, SearchIcon, TrashIcon } from "./Icons.jsx";

const LANG_NAME = { te: "Telugu", ta: "Tamil", kn: "Kannada", ml: "Malayalam", hi: "Hindi" };

export default function HistoryTab({ user, records, onRefresh }) {
  const [search, setSearch] = useState("");
  const [langFilter, setLangFilter] = useState("all");
  const [inspectItem, setInspectItem] = useState(null);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return (records || []).filter((r) => {
      if (r.source_type === "stream") return false;
      if (langFilter !== "all" && r.detected_language !== langFilter) return false;
      if (q && !`${r.original_text} ${r.normalized_text}`.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [records, search, langFilter]);

  const handleDelete = async (id) => {
    await deleteAnalysisById(id);
    onRefresh();
  };

  const handleClear = async () => {
    if (!window.confirm("Clear all your private analysis history stored in SQLite?")) return;
    await clearUserAnalyses(user.email);
    onRefresh();
  };

  return (
    <div className="space-y-4">
      {/* Header Bar */}
      <div className="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-4 shadow-xs flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-bold text-slate-900 dark:text-white">Analysis History</h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Private user-scoped records stored in SQLite ({filtered.length} total).
          </p>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          <div className="flex items-center gap-2 px-3 py-1.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800">
            <SearchIcon className="w-3.5 h-3.5 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search text..."
              className="bg-transparent text-xs text-slate-800 dark:text-slate-100 outline-none w-40"
            />
          </div>

          <select
            value={langFilter}
            onChange={(e) => setLangFilter(e.target.value)}
            className="px-3 py-1.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-xs font-semibold text-slate-700 dark:text-slate-200 outline-none"
          >
            <option value="all">All Languages</option>
            <option value="te">Telugu</option>
            <option value="ta">Tamil</option>
            <option value="kn">Kannada</option>
            <option value="ml">Malayalam</option>
            <option value="hi">Hindi</option>
          </select>

          <button
            type="button"
            onClick={handleClear}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-rose-50 dark:bg-rose-500/20 hover:bg-rose-100 border border-rose-200 dark:border-rose-500/30 text-rose-700 dark:text-rose-300 text-xs font-bold cursor-pointer"
          >
            <TrashIcon className="w-3.5 h-3.5" />
            <span>Clear History</span>
          </button>
        </div>
      </div>

      {/* Records List */}
      {filtered.length === 0 ? (
        <div className="bg-white dark:bg-slate-900 rounded-2xl border border-dashed border-slate-300 dark:border-slate-700 p-10 text-center text-sm text-slate-500 dark:text-slate-400">
          No analysis records found. Run an inference in Multimodal Studio to populate your SQLite history.
        </div>
      ) : (
        <div className="space-y-3">
          {filtered.map((r) => (
            <div
              key={r.id}
              className="vs-card-hover bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-4 shadow-xs flex flex-col sm:flex-row sm:items-center justify-between gap-4"
            >
              <div>
                <div className="flex items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400 mb-1.5">
                  <span className="px-2 py-0.5 rounded-md bg-indigo-50 dark:bg-indigo-500/20 text-indigo-700 dark:text-indigo-300 font-bold">
                    {LANG_NAME[r.detected_language] || r.detected_language}
                  </span>
                  <span className="px-2 py-0.5 rounded-md bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 font-bold uppercase">
                    {r.source_type}
                  </span>
                  <span>{new Date(r.created_at_ms).toLocaleString()}</span>
                </div>

                <div className="text-sm font-bold text-slate-900 dark:text-white">{r.original_text}</div>
                <div className="text-xs text-slate-500 dark:text-slate-400 mt-0.5 mb-2.5">
                  Normalized: {r.normalized_text}
                </div>

                <div className="flex flex-wrap gap-1.5">
                  <span className="px-2.5 py-0.5 rounded-md bg-emerald-50 dark:bg-emerald-500/20 text-emerald-700 dark:text-emerald-300 text-xs font-semibold">
                    Sentiment: {SENTIMENT_EMOJIS[r.sentiment_label] ? `${SENTIMENT_EMOJIS[r.sentiment_label]} ` : ""}{r.sentiment_label} ({Math.round(r.sentiment_conf * 100)}%)
                  </span>
                  <span
                    className={`px-2.5 py-0.5 rounded-md text-xs font-semibold ${
                      r.offensive_label === "Offensive"
                        ? "bg-rose-50 dark:bg-rose-500/20 text-rose-700 dark:text-rose-300"
                        : "bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300"
                    }`}
                  >
                    {OFFENSIVE_EMOJIS[r.offensive_label] ? `${OFFENSIVE_EMOJIS[r.offensive_label]} ` : ""}{r.offensive_label}
                  </span>
                  <span className="px-2.5 py-0.5 rounded-md bg-amber-50 dark:bg-amber-500/20 text-amber-700 dark:text-amber-300 text-xs font-semibold">
                    Emotion: {EMOTION_EMOJIS[r.emotion_label] ? `${EMOTION_EMOJIS[r.emotion_label]} ` : ""}{r.emotion_label} ({Math.round(r.emotion_conf * 100)}%)
                  </span>
                </div>
              </div>

              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={() => setInspectItem(r)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 hover:bg-slate-50 dark:hover:bg-slate-700 text-xs font-semibold text-slate-700 dark:text-slate-200 cursor-pointer"
                >
                  <EyeIcon className="w-3.5 h-3.5" />
                  <span>Details</span>
                </button>
                <button
                  type="button"
                  onClick={() => handleDelete(r.id)}
                  className="p-2 rounded-xl border border-rose-200 dark:border-rose-500/30 bg-rose-50/70 dark:bg-rose-500/20 hover:bg-rose-100 text-rose-600 dark:text-rose-300 cursor-pointer"
                  aria-label="Delete record"
                >
                  <TrashIcon className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Inspection Modal */}
      {inspectItem && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/60 backdrop-blur-xs">
          <div className="vs-fade-in bg-white dark:bg-slate-900 rounded-3xl max-w-2xl w-full p-6 shadow-2xl max-h-[85vh] overflow-y-auto space-y-4 border border-slate-200 dark:border-slate-800">
            <div className="flex items-center justify-between">
              <h3 className="text-base font-bold text-slate-900 dark:text-white">Detailed Inference Record</h3>
              <button
                type="button"
                onClick={() => setInspectItem(null)}
                className="px-3 py-1 rounded-lg bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 text-xs font-bold text-slate-700 dark:text-slate-200 cursor-pointer"
              >
                ✕ Close
              </button>
            </div>

            <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-sm font-semibold text-slate-900 dark:text-white">
              {inspectItem.original_text}
            </div>
            <div className="p-3 rounded-xl bg-indigo-50/60 dark:bg-indigo-500/15 border border-indigo-200 dark:border-indigo-500/30 text-xs text-slate-800 dark:text-slate-200">
              <strong className="text-indigo-700 dark:text-indigo-300">Normalized / Transliterated:</strong> {inspectItem.normalized_text}
            </div>

            <div>
              <div className="text-xs font-bold text-slate-700 dark:text-slate-300 mb-2">Subword Token Attention Heatmap</div>
              <div className="flex flex-wrap gap-1.5 p-3 rounded-xl bg-slate-50 dark:bg-slate-800 border border-slate-200 dark:border-slate-700">
                {(inspectItem.token_attentions || []).map((t, i) => (
                  <span
                    key={`${t.token}-${i}`}
                    className="px-2 py-1 rounded-md bg-indigo-100 dark:bg-indigo-500/25 text-indigo-900 dark:text-indigo-200 font-mono text-xs font-bold"
                  >
                    {t.token} ({t.weight.toFixed(2)})
                  </span>
                ))}
              </div>
            </div>

            <div className="flex justify-end">
              <button
                type="button"
                onClick={() => exportAcademicReport(inspectItem)}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-slate-900 dark:bg-indigo-600 text-white text-xs font-bold cursor-pointer"
              >
                <PrintIcon className="w-3.5 h-3.5" />
                <span>Export PDF / Print</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
