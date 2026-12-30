import React, { useEffect, useMemo, useState } from "react";
import { analyzePost, EMOTION_EMOJIS, fetchStreamSamples, OFFENSIVE_EMOJIS, SENTIMENT_EMOJIS } from "../utils/nlpClient.js";
import { LiveEmotionHorizontalBars } from "./Charts.jsx";
import { StreamIcon } from "./Icons.jsx";

export default function StreamTab({ user, onRecordSaved }) {
  const [running, setRunning] = useState(false);
  const [langFilter, setLangFilter] = useState("all");
  const [tagFilter, setTagFilter] = useState("all");
  const [posts, setPosts] = useState([]);
  const [samples, setSamples] = useState([]);
  const [countdown, setCountdown] = useState(30);

  useEffect(() => {
    fetchStreamSamples().then(setSamples);
  }, []);

  const ingestOne = async () => {
    const langMap = { te: "Telugu", ta: "Tamil", kn: "Kannada", ml: "Malayalam" };
    const pool = samples.filter((s) => {
      if (langFilter !== "all" && s.language !== langMap[langFilter]) return false;
      if (tagFilter !== "all" && !s.text.toLowerCase().includes(tagFilter.toLowerCase())) return false;
      return true;
    });
    const activePool = pool.length ? pool : samples;
    if (!activePool.length) return;
    const pick = activePool[Math.floor(Math.random() * activePool.length)];
    const res = await analyzePost({
      user_email: user.email,
      text: pick.text,
      source_type: "stream",
      language_hint: "auto",
      backbone: "muril",
      save: false,
    });
    setPosts((prev) => [res, ...prev].slice(0, 40));
  };

  useEffect(() => {
    if (!running) return undefined;
    const streamTimer = setInterval(() => {
      ingestOne();
    }, 1800);
    const cdTimer = setInterval(() => {
      setCountdown((c) => (c <= 1 ? 30 : c - 1));
    }, 1000);
    return () => {
      clearInterval(streamTimer);
      clearInterval(cdTimer);
    };
  }, [running, langFilter, tagFilter, samples]);

  const emoCounts = useMemo(() => {
    const c = { Joy: 0, Anger: 0, Sadness: 0, Fear: 0, Surprise: 0, Disgust: 0 };
    posts.forEach((p) => {
      c[p.emotion_label] = (c[p.emotion_label] || 0) + 1;
    });
    return c;
  }, [posts]);

  return (
    <div className="space-y-5">
      {/* Header Card */}
      <div className="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-5 shadow-xs space-y-4">
        <div className="flex flex-col md:flex-row md:items-start justify-between gap-4">
          <div>
            <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-amber-50 dark:bg-amber-500/15 border border-amber-200 dark:border-amber-500/30 text-amber-800 dark:text-amber-300 text-[11px] font-bold mb-2">
              ⓘ Research Demo Mode • Permitted DravidianCodeMix Sample Stream (No Fabricated Live Tweets)
            </div>
            <h2 className="text-lg font-bold text-slate-900 dark:text-white">
              Twitter / X Regional Code-Mixed Stream Monitor
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Real-time multi-task classification on incoming regional hashtag feeds with 30-second emotion chart refresh cycles.
            </p>
          </div>

          <button
            type="button"
            onClick={() => setRunning((r) => !r)}
            className={`vs-btn-glow px-4 py-2.5 rounded-xl text-white text-xs font-bold shadow-sm shrink-0 cursor-pointer ${
              running
                ? "bg-rose-600 hover:bg-rose-500"
                : "bg-emerald-600 hover:bg-emerald-500"
            }`}
          >
            {running ? "⏸ Pause Stream Monitor" : "▶ Start Stream Monitor"}
          </button>
        </div>

        <div className="flex items-center gap-2.5 flex-wrap">
          <select
            value={langFilter}
            onChange={(e) => setLangFilter(e.target.value)}
            className="px-3 py-1.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-xs font-semibold text-slate-700 dark:text-slate-200 outline-none"
          >
            <option value="all">All Dravidian Languages</option>
            <option value="te">Telugu</option>
            <option value="ta">Tamil</option>
            <option value="kn">Kannada</option>
            <option value="ml">Malayalam</option>
          </select>

          <select
            value={tagFilter}
            onChange={(e) => setTagFilter(e.target.value)}
            className="px-3 py-1.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-xs font-semibold text-slate-700 dark:text-slate-200 outline-none"
          >
            <option value="all">All Regional Hashtags</option>
            <option value="#Tollywood">#TeluguCinema / #Tollywood</option>
            <option value="#Kollywood">#Kollywood</option>
            <option value="#Sandalwood">#Sandalwood</option>
            <option value="#Mollywood">#Mollywood</option>
          </select>
        </div>
      </div>

      {/* Feed + Live Emotion Distribution */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-8 bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-5 shadow-xs">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white mb-3">
            Incoming Classified Posts ({posts.length})
          </h3>
          {posts.length === 0 ? (
            <div className="border border-dashed border-slate-200 dark:border-slate-700 rounded-2xl bg-slate-50/70 dark:bg-slate-800/40 py-12 px-6 text-center">
              <StreamIcon className="w-7 h-7 text-slate-400 mx-auto mb-2" />
              <p className="text-xs text-slate-600 dark:text-slate-400 font-medium">
                Click "Start Stream Monitor" to classify incoming Dravidian posts in real time
              </p>
            </div>
          ) : (
            <div className="space-y-2.5 max-h-[420px] overflow-y-auto pr-1">
              {posts.map((p, idx) => (
                <div key={`${p.id}-${idx}`} className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700">
                  <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400 mb-1">
                    <span className="px-2 py-0.5 rounded-md bg-indigo-50 dark:bg-indigo-500/20 text-indigo-700 dark:text-indigo-300 font-bold uppercase">
                      {p.detected_language}
                    </span>
                    <span>{p.latency_ms} ms</span>
                  </div>
                  <div className="text-xs font-semibold text-slate-900 dark:text-white mb-2">{p.original_text}</div>
                  <div className="flex flex-wrap gap-1.5 text-[11px] font-semibold">
                    <span className="px-2 py-0.5 rounded bg-emerald-50 dark:bg-emerald-500/20 text-emerald-700 dark:text-emerald-300">
                      {SENTIMENT_EMOJIS[p.sentiment_label] ? `${SENTIMENT_EMOJIS[p.sentiment_label]} ` : ""}{p.sentiment_label}
                    </span>
                    <span
                      className={`px-2 py-0.5 rounded ${
                        p.offensive_label === "Offensive"
                          ? "bg-rose-50 dark:bg-rose-500/20 text-rose-700 dark:text-rose-300"
                          : "bg-slate-200/70 dark:bg-slate-700 text-slate-700 dark:text-slate-200"
                      }`}
                    >
                      {OFFENSIVE_EMOJIS[p.offensive_label] ? `${OFFENSIVE_EMOJIS[p.offensive_label]} ` : ""}{p.offensive_label}
                    </span>
                    <span className="px-2 py-0.5 rounded bg-amber-50 dark:bg-amber-500/20 text-amber-700 dark:text-amber-300">
                      {EMOTION_EMOJIS[p.emotion_label] ? `${EMOTION_EMOJIS[p.emotion_label]} ` : ""}{p.emotion_label}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="lg:col-span-4 bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-5 shadow-xs">
          <div className="flex items-start justify-between mb-3">
            <div>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">Live Emotion Distribution</h3>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Auto-syncs every 30 seconds ({countdown}s).
              </p>
            </div>
            <button
              type="button"
              onClick={ingestOne}
              className="text-xs font-bold text-indigo-600 dark:text-indigo-400 hover:underline cursor-pointer"
            >
              Refresh Now
            </button>
          </div>
          <LiveEmotionHorizontalBars counts={emoCounts} />
        </div>
      </div>
    </div>
  );
}
