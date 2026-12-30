import React from "react";
import { EMOTION_EMOJIS } from "../utils/nlpClient.js";

const SENTIMENT_COLORS = {
  Positive: "#10b981",
  Negative: "#ef4444",
  Neutral: "#64748b",
  "Mixed-Feelings": "#f59e0b",
};

const EMOTION_COLORS = {
  Joy: "#10b981",
  Anger: "#ef4444",
  Sadness: "#3b82f6",
  Fear: "#8b5cf6",
  Surprise: "#f59e0b",
  Disgust: "#ec4899",
};

const EMOTION_GRADIENTS = {
  Joy: "from-emerald-400 to-emerald-600",
  Anger: "from-rose-400 to-red-600",
  Sadness: "from-sky-400 to-blue-600",
  Fear: "from-violet-400 to-purple-600",
  Surprise: "from-amber-400 to-orange-500",
  Disgust: "from-pink-400 to-fuchsia-600",
};

export function SentimentDonutChart({ counts }) {
  const entries = [
    ["Positive", counts.Positive || 0],
    ["Negative", counts.Negative || 0],
    ["Neutral", counts.Neutral || 0],
    ["Mixed-Feelings", counts["Mixed-Feelings"] || 0],
  ];
  const total = entries.reduce((sum, [, v]) => sum + v, 0);
  const r = 56;
  const cx = 80;
  const cy = 80;
  const circ = 2 * Math.PI * r;
  let offset = 0;

  return (
    <div className="flex flex-col items-center">
      <div className="relative">
        <svg viewBox="0 0 160 160" className="w-44 h-44 drop-shadow-sm">
          <circle
            cx={cx}
            cy={cy}
            r={r}
            fill="none"
            className="stroke-slate-100 dark:stroke-slate-800"
            strokeWidth="20"
          />
          {total > 0 &&
            entries
              .filter(([, val]) => val > 0)
              .map(([lbl, val]) => {
                const frac = val / total;
                const dash = frac * circ;
                const seg = (
                  <circle
                    key={lbl}
                    cx={cx}
                    cy={cy}
                    r={r}
                    fill="none"
                    stroke={SENTIMENT_COLORS[lbl]}
                    strokeWidth="20"
                    strokeDasharray={`${dash} ${circ - dash}`}
                    strokeDashoffset={-offset}
                    transform={`rotate(-90 ${cx} ${cy})`}
                    className="transition-all duration-500"
                  >
                    <title>{`${lbl}: ${val} (${((val / total) * 100).toFixed(1)}%)`}</title>
                  </circle>
                );
                offset += dash;
                return seg;
              })}
          <text
            x={cx}
            y={cy - 4}
            textAnchor="middle"
            fontSize="24"
            fontWeight="800"
            className="fill-slate-900 dark:fill-white"
          >
            {total}
          </text>
          <text
            x={cx}
            y={cy + 14}
            textAnchor="middle"
            fontSize="9.5"
            fontWeight="600"
            className="fill-slate-500 dark:fill-slate-400"
          >
            TOTAL POSTS
          </text>
        </svg>
      </div>
      <div className="grid grid-cols-2 gap-2 w-full mt-2 text-xs">
        {entries.map(([lbl, val]) => {
          const pct = total > 0 ? ((val / total) * 100).toFixed(0) : "0";
          return (
            <div
              key={lbl}
              className="flex items-center justify-between gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-50 dark:bg-slate-800/70 border border-slate-200/70 dark:border-slate-700/70"
            >
              <span className="inline-flex items-center gap-1.5 font-semibold text-slate-700 dark:text-slate-200 truncate">
                <span
                  className="w-2.5 h-2.5 rounded-full shrink-0"
                  style={{ backgroundColor: SENTIMENT_COLORS[lbl] }}
                />
                {lbl === "Mixed-Feelings" ? "Mixed" : lbl}
              </span>
              <span className="font-bold text-slate-900 dark:text-white shrink-0">
                {val} <span className="text-[10px] font-medium text-slate-400">({pct}%)</span>
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function OffensiveLineChart({ points }) {
  const w = 300;
  const h = 180;
  const padL = 38;
  const padR = 16;
  const padT = 18;
  const padB = 28;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const coords = (points || []).map((pt, i) => {
    const x = points.length <= 1 ? padL + plotW / 2 : padL + (i / (points.length - 1)) * plotW;
    const y = padT + plotH - (Math.min(100, pt.rate) / 100) * plotH;
    return { x, y, rate: pt.rate, label: pt.label };
  });

  const linePath = coords.map((p, idx) => `${idx === 0 ? "M" : "L"}${p.x},${p.y}`).join(" ");
  const areaPath =
    coords.length > 1
      ? `${linePath} L${coords[coords.length - 1].x},${padT + plotH} L${coords[0].x},${padT + plotH} Z`
      : "";

  const latestRate = coords.length ? coords[coords.length - 1].rate.toFixed(1) : "0.0";
  const labelStep = coords.length > 8 ? Math.ceil(coords.length / 6) : 1;

  return (
    <div className="flex flex-col">
      <div className="flex items-center justify-between mb-2">
        <span className="text-xs text-slate-500 dark:text-slate-400 font-medium">
          Running trend across {coords.length} post(s)
        </span>
        <span
          className={`px-2 py-0.5 rounded-full text-[11px] font-bold ${
            Number(latestRate) >= 25
              ? "bg-rose-50 dark:bg-rose-500/20 text-rose-600 dark:text-rose-300"
              : "bg-emerald-50 dark:bg-emerald-500/20 text-emerald-600 dark:text-emerald-300"
          }`}
        >
          Current: {latestRate}%
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-48">
        <defs>
          <linearGradient id="offAreaGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#ef4444" stopOpacity="0.32" />
            <stop offset="100%" stopColor="#ef4444" stopOpacity="0.02" />
          </linearGradient>
        </defs>
        <line x1={padL} y1={padT} x2={w - padR} y2={padT} strokeDasharray="3 3" className="stroke-slate-200 dark:stroke-slate-800" />
        <line x1={padL} y1={padT + plotH / 2} x2={w - padR} y2={padT + plotH / 2} strokeDasharray="3 3" className="stroke-slate-200 dark:stroke-slate-800" />
        <line x1={padL} y1={padT + plotH} x2={w - padR} y2={padT + plotH} className="stroke-slate-300 dark:stroke-slate-700" />
        <text x="4" y={padT + 4} fontSize="10" className="fill-slate-500 dark:fill-slate-400">100%</text>
        <text x="10" y={padT + plotH / 2 + 4} fontSize="10" className="fill-slate-500 dark:fill-slate-400">50%</text>
        <text x="16" y={padT + plotH + 4} fontSize="10" className="fill-slate-500 dark:fill-slate-400">0%</text>
        {areaPath && <path d={areaPath} fill="url(#offAreaGrad)" />}
        {coords.length > 1 && (
          <path d={linePath} fill="none" stroke="#ef4444" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
        )}
        {coords.map((p, idx) => {
          const showLabel = idx % labelStep === 0 || idx === coords.length - 1;
          return (
            <g key={idx}>
              <circle cx={p.x} cy={p.y} r="4.2" fill="#ef4444" className="stroke-white dark:stroke-slate-900" strokeWidth="2">
                <title>{`${p.label}: ${p.rate.toFixed(1)}%`}</title>
              </circle>
              {showLabel && (
                <text x={p.x} y={h - 8} textAnchor="middle" fontSize="9.5" className="fill-slate-500 dark:fill-slate-400">
                  {p.label}
                </text>
              )}
            </g>
          );
        })}
        {coords.length === 0 && (
          <text x={w / 2} y={h / 2} textAnchor="middle" fontSize="11" className="fill-slate-400">
            No data yet
          </text>
        )}
      </svg>
    </div>
  );
}

export function EmotionBarChart({ counts }) {
  const emotions = ["Joy", "Anger", "Sadness", "Fear", "Surprise", "Disgust"];
  const maxVal = Math.max(1, ...emotions.map((e) => counts[e] || 0));

  return (
    <div className="flex flex-col justify-between h-full">
      <div className="grid grid-cols-6 gap-2 items-end h-44 pt-6 pb-2 border-b border-slate-200 dark:border-slate-700/80">
        {emotions.map((emo) => {
          const val = counts[emo] || 0;
          const heightPct = val > 0 ? Math.max(12, Math.round((val / maxVal) * 100)) : 4;
          return (
            <div key={emo} className="flex flex-col items-center justify-end h-full group">
              <span className="text-xs font-extrabold text-slate-900 dark:text-white mb-1 tabular-nums">
                {val}
              </span>
              <div className="w-full max-w-[34px] h-full flex items-end">
                <div
                  title={`${emo}: ${val}`}
                  className={`vs-bar-animate w-full rounded-t-xl bg-gradient-to-t ${EMOTION_GRADIENTS[emo]} shadow-sm transition-all duration-300 group-hover:brightness-110`}
                  style={{ height: `${heightPct}%`, opacity: val === 0 ? 0.25 : 1 }}
                />
              </div>
            </div>
          );
        })}
      </div>
      <div className="grid grid-cols-6 gap-1 pt-2.5">
        {emotions.map((emo) => (
          <div key={emo} className="flex flex-col items-center text-center min-w-0">
            <span className="text-base leading-none mb-1">{EMOTION_EMOJIS[emo] || ""}</span>
            <span className="text-[10.5px] font-bold text-slate-700 dark:text-slate-200 truncate w-full">
              {emo}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function LanguageBreakdownBars({ records }) {
  const langs = [
    { code: "te", name: "Telugu", native: "తెలుగు", cls: "from-indigo-500 to-violet-500" },
    { code: "ta", name: "Tamil", native: "தமிழ்", cls: "from-cyan-500 to-blue-500" },
    { code: "kn", name: "Kannada", native: "ಕನ್ನಡ", cls: "from-amber-400 to-orange-500" },
    { code: "ml", name: "Malayalam", native: "മലയാളം", cls: "from-pink-500 to-rose-500" },
    { code: "hi", name: "Hindi", native: "हिन्दी", cls: "from-emerald-400 to-teal-500" },
  ];
  const counts = {};
  (records || []).forEach((r) => {
    counts[r.detected_language] = (counts[r.detected_language] || 0) + 1;
  });
  const total = Math.max(1, (records || []).length);

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
      {langs.map((l) => {
        const val = counts[l.code] || 0;
        const pct = Math.round((val / total) * 100);
        return (
          <div
            key={l.code}
            className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200/80 dark:border-slate-700/70"
          >
            <div className="flex items-center justify-between mb-1">
              <span className="text-xs font-bold text-slate-800 dark:text-slate-100">{l.name}</span>
              <span className="text-[11px] font-semibold text-slate-500 dark:text-slate-400">{l.native}</span>
            </div>
            <div className="flex items-baseline justify-between mb-2">
              <span className="text-lg font-extrabold text-slate-900 dark:text-white">{val}</span>
              <span className="text-[11px] font-bold text-indigo-600 dark:text-indigo-400">{records?.length ? pct : 0}%</span>
            </div>
            <div className="w-full h-2 rounded-full bg-slate-200/80 dark:bg-slate-700 overflow-hidden">
              <div
                className={`vs-bar-animate h-full rounded-full bg-gradient-to-r ${l.cls}`}
                style={{ width: `${val === 0 ? 0 : Math.max(6, pct)}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function LiveEmotionHorizontalBars({ counts }) {
  const emotions = ["Joy", "Anger", "Sadness", "Fear", "Surprise", "Disgust"];
  const maxVal = Math.max(1, ...emotions.map((e) => counts[e] || 0));

  return (
    <div className="space-y-3">
      {emotions.map((emo) => {
        const val = counts[emo] || 0;
        const pct = Math.min(100, (val / maxVal) * 100);
        return (
          <div key={emo}>
            <div className="flex items-center justify-between text-xs font-semibold text-slate-700 dark:text-slate-200 mb-1">
              <span>{EMOTION_EMOJIS[emo] ? `${EMOTION_EMOJIS[emo]} ` : ""}{emo}</span>
              <span>{val}</span>
            </div>
            <div className="w-full h-2 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
              <div
                className="h-full rounded-full transition-all duration-300"
                style={{ width: `${val === 0 ? 0 : pct}%`, backgroundColor: EMOTION_COLORS[emo] }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function BenchmarkGroupedChart({ runs }) {
  const main = (runs || []).filter((r) => r.language_scope === "All Dravidian").slice(0, 4);
  if (!main.length) return null;
  const w = 520;
  const h = 215;
  const padL = 36;
  const padT = 18;
  const padB = 42;
  const plotH = h - padT - padB;
  const groupW = (w - padL - 12) / main.length;

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-52">
      <line x1={padL} y1={padT + plotH} x2={w - 8} y2={padT + plotH} stroke="#64748b" strokeOpacity="0.35" />
      <line
        x1={padL}
        y1={padT + plotH * 0.35}
        x2={w - 8}
        y2={padT + plotH * 0.35}
        stroke="#10b981"
        strokeDasharray="4 3"
      />
      <text x="4" y={padT + plotH * 0.35 + 3} fontSize="9.5" fill="#10b981" fontWeight="700">
        0.65
      </text>
      {main.map((r, i) => {
        const gx = padL + i * groupW;
        const bw = Math.min(18, groupW / 4);
        const items = [
          { v: Number(r.sentiment_macro_f1 || 0), c: "#10b981", lbl: "Sentiment" },
          { v: Number(r.offensive_macro_f1 || 0), c: "#3b82f6", lbl: "Offensive" },
          { v: Number(r.emotion_macro_f1 || 0), c: "#f59e0b", lbl: "Emotion" },
        ];
        const short = r.run_name.replace("VaakSetu ", "").slice(0, 17);
        return (
          <g key={i}>
            {items.map((it, k) => {
              const bh = Math.max(4, it.v * plotH);
              const bx = gx + 12 + k * (bw + 4);
              const by = padT + plotH - bh;
              return (
                <rect key={k} x={bx} y={by} width={bw} height={bh} rx="3" fill={it.c}>
                  <title>{`${r.run_name} • ${it.lbl}: ${it.v.toFixed(4)}`}</title>
                </rect>
              );
            })}
            <text x={gx + groupW / 2} y={h - 14} textAnchor="middle" fontSize="9" className="fill-slate-500 dark:fill-slate-400">
              {short}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
