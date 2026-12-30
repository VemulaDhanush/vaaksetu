import React, { useMemo, useState } from "react";
import { EMOTION_EMOJIS, OFFENSIVE_EMOJIS, SENTIMENT_EMOJIS } from "../utils/nlpClient.js";
import { EmotionBarChart, LanguageBreakdownBars, OffensiveLineChart, SentimentDonutChart } from "./Charts.jsx";

const LANG_NAME = { te: "Telugu", ta: "Tamil", kn: "Kannada", ml: "Malayalam", hi: "Hindi" };

export default function AnalyticsTab({ records }) {
  const [langFilter, setLangFilter] = useState("all");
  const [timeFilter, setTimeFilter] = useState("all");

  const filtered = useMemo(() => {
    const now = Date.now();
    return (records || []).filter((r) => {
      if (langFilter !== "all" && r.detected_language !== langFilter) return false;
      if (timeFilter === "24h" && now - r.created_at_ms > 24 * 3600 * 1000) return false;
      if (timeFilter === "7d" && now - r.created_at_ms > 7 * 24 * 3600 * 1000) return false;
      return true;
    });
  }, [records, langFilter, timeFilter]);

  const sentCounts = useMemo(() => {
    const c = { Positive: 0, Negative: 0, Neutral: 0, "Mixed-Feelings": 0 };
    filtered.forEach((r) => {
      c[r.sentiment_label] = (c[r.sentiment_label] || 0) + 1;
    });
    return c;
  }, [filtered]);

  const emoCounts = useMemo(() => {
    const c = { Joy: 0, Anger: 0, Sadness: 0, Fear: 0, Surprise: 0, Disgust: 0 };
    filtered.forEach((r) => {
      c[r.emotion_label] = (c[r.emotion_label] || 0) + 1;
    });
    return c;
  }, [filtered]);

  const offensiveSeries = useMemo(() => {
    if (!filtered.length) return [];
    const chron = [...filtered].reverse();
    let offRunning = 0;
    return chron.map((r, i) => {
      if (r.offensive_label === "Offensive") offRunning += 1;
      return {
        label: `t${i + 1}`,
        rate: (offRunning / (i + 1)) * 100,
      };
    });
  }, [filtered]);

  return (
    <div className="space-y-5">
      <div className="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-4 shadow-xs flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-bold text-slate-900 dark:text-white">
            Interactive Sentiment, Offensive &amp; Emotion Analytics
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Real-time distributions computed across your stored Dravidian code-mixed analyses.
          </p>
        </div>
        <div className="flex items-center gap-2">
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
          <select
            value={timeFilter}
            onChange={(e) => setTimeFilter(e.target.value)}
            className="px-3 py-1.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-xs font-semibold text-slate-700 dark:text-slate-200 outline-none"
          >
            <option value="all">All Time</option>
            <option value="7d">Last 7 Days</option>
            <option value="24h">Last 24 Hours</option>
          </select>
        </div>
      </div>

      {/* 3 Chart Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="vs-card-hover bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-4 shadow-xs">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white mb-3">1. Sentiment Distribution</h3>
          <SentimentDonutChart counts={sentCounts} />
        </div>
        <div className="vs-card-hover bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-4 shadow-xs">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white mb-3">2. Cumulative Offensive Rate (%)</h3>
          <OffensiveLineChart points={offensiveSeries} />
        </div>
        <div className="vs-card-hover bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-4 shadow-xs flex flex-col">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white mb-3">3. Emotion Classification Counts</h3>
          <div className="flex-1 flex flex-col justify-between">
            <EmotionBarChart counts={emoCounts} />
          </div>
        </div>
      </div>

      {/* 4. Language Distribution Breakdown */}
      <div className="vs-card-hover bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-4 shadow-xs">
        <h3 className="text-sm font-bold text-slate-900 dark:text-white mb-3">4. Language Distribution (5 Languages)</h3>
        <LanguageBreakdownBars records={filtered} />
      </div>

      {/* Recent Classified Posts Table */}
      <div className="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-4 shadow-xs">
        <h3 className="text-sm font-bold text-slate-900 dark:text-white mb-3">Recent Classified Posts Table</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400 uppercase text-[11px]">
                <th className="py-2.5 px-2">LANGUAGE</th>
                <th className="py-2.5 px-2">ORIGINAL TEXT</th>
                <th className="py-2.5 px-2">SENTIMENT</th>
                <th className="py-2.5 px-2">OFFENSIVE</th>
                <th className="py-2.5 px-2">EMOTION</th>
                <th className="py-2.5 px-2">LATENCY</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {filtered.length === 0 ? (
                <tr>
                  <td colSpan={6} className="py-6 text-center text-slate-400">
                    No classified posts yet for this filter.
                  </td>
                </tr>
              ) : (
                filtered.slice(0, 30).map((r) => (
                  <tr key={r.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/50">
                    <td className="py-2.5 px-2 font-semibold text-indigo-600 dark:text-indigo-400">
                      {LANG_NAME[r.detected_language] || r.detected_language}
                    </td>
                    <td className="py-2.5 px-2 text-slate-800 dark:text-slate-200 max-w-md truncate">{r.original_text}</td>
                    <td className="py-2.5 px-2 font-medium text-slate-700 dark:text-slate-300">
                      {SENTIMENT_EMOJIS[r.sentiment_label] ? `${SENTIMENT_EMOJIS[r.sentiment_label]} ` : ""}{r.sentiment_label} ({Math.round(r.sentiment_conf * 100)}%)
                    </td>
                    <td className="py-2.5 px-2">
                      <span
                        className={`px-2 py-0.5 rounded-md font-bold ${
                          r.offensive_label === "Offensive"
                            ? "bg-rose-50 dark:bg-rose-500/20 text-rose-700 dark:text-rose-300"
                            : "bg-emerald-50 dark:bg-emerald-500/20 text-emerald-700 dark:text-emerald-300"
                        }`}
                      >
                        {OFFENSIVE_EMOJIS[r.offensive_label] ? `${OFFENSIVE_EMOJIS[r.offensive_label]} ` : ""}{r.offensive_label}
                      </span>
                    </td>
                    <td className="py-2.5 px-2 font-medium text-slate-700 dark:text-slate-300">
                      {EMOTION_EMOJIS[r.emotion_label] ? `${EMOTION_EMOJIS[r.emotion_label]} ` : ""}{r.emotion_label}
                    </td>
                    <td className="py-2.5 px-2 text-slate-500 dark:text-slate-400">{r.latency_ms} ms</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
