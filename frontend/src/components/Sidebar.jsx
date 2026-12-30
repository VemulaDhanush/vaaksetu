import React from "react";
import {
  AnalyticsIcon,
  BenchmarkIcon,
  HistoryIcon,
  OverviewIcon,
  SparklesIcon,
  StreamIcon,
} from "./Icons.jsx";

const TABS = [
  { id: "overview", label: "Overview", Icon: OverviewIcon, accent: "from-indigo-600 to-violet-600" },
  { id: "studio", label: "Multimodal Studio", Icon: SparklesIcon, accent: "from-violet-600 to-fuchsia-600" },
  { id: "analytics", label: "Analytics", Icon: AnalyticsIcon, accent: "from-blue-600 to-cyan-500" },
  { id: "history", label: "History", Icon: HistoryIcon, accent: "from-emerald-600 to-teal-500" },
  { id: "stream", label: "X Stream Monitor", Icon: StreamIcon, accent: "from-amber-500 to-orange-500" },
  { id: "benchmarks", label: "Model Benchmarks", Icon: BenchmarkIcon, accent: "from-pink-600 to-rose-500" },
];

export default function Sidebar({ activeTab, setActiveTab, userRecordCount }) {
  return (
    <aside className="w-full lg:w-64 shrink-0">
      <div className="lg:sticky lg:top-20 bg-white dark:bg-slate-900 rounded-2xl border border-slate-200/90 dark:border-slate-800 p-3 shadow-sm space-y-2 transition-colors">
        <div className="px-3 pt-1 pb-2 text-[10px] font-bold tracking-wider text-slate-400 uppercase">
          Navigation Workspace
        </div>

        <nav className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-1 gap-1.5">
          {TABS.map(({ id, label, Icon, accent }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`group relative w-full flex items-center justify-between gap-2.5 px-3.5 py-2.5 rounded-xl text-xs font-bold transition-all cursor-pointer ${
                  active
                    ? `bg-gradient-to-r ${accent} text-white shadow-lg shadow-indigo-500/35 ring-1 ring-white/25 scale-[1.01]`
                    : "text-slate-600 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 hover:text-indigo-600 dark:hover:text-indigo-300 hover:translate-x-0.5"
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <span
                    className={`w-7 h-7 rounded-lg flex items-center justify-center transition ${
                      active
                        ? "bg-white/20 text-white"
                        : "bg-slate-100 dark:bg-slate-800 text-slate-500 dark:text-slate-400 group-hover:bg-indigo-50 dark:group-hover:bg-indigo-500/20 group-hover:text-indigo-600 dark:group-hover:text-indigo-300"
                    }`}
                  >
                    <Icon className="w-4 h-4" />
                  </span>
                  <span>{label}</span>
                </span>

                {id === "history" && (
                  <span
                    className={`px-2 py-0.5 rounded-full text-[10px] font-extrabold ${
                      active ? "bg-white/25 text-white" : "bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300"
                    }`}
                  >
                    {userRecordCount}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="hidden lg:block pt-3 mt-3 border-t border-slate-100 dark:border-slate-800">
          <div className="p-3 rounded-xl bg-gradient-to-br from-indigo-50 via-violet-50 to-cyan-50 dark:from-indigo-950/60 dark:via-slate-900 dark:to-cyan-950/40 border border-indigo-100 dark:border-indigo-500/25">
            <div className="text-[11px] font-bold text-indigo-900 dark:text-indigo-200 mb-1">Dravidian MTL Engine</div>
            <p className="text-[11px] text-slate-600 dark:text-slate-300 leading-relaxed">
              తెలుగు • தமிழ் • ಕನ್ನಡ • മലയാളം • हिन्दी
            </p>
            <div className="mt-2 flex items-center gap-1.5 text-[10px] font-semibold text-emerald-700 dark:text-emerald-400">
              <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
              <span>Shared Encoder Ready</span>
            </div>
          </div>
        </div>
      </div>
    </aside>
  );
}
