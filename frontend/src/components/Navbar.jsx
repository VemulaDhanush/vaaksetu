import React from "react";
import { LogoutIcon, MoonIcon, SunIcon } from "./Icons.jsx";

export default function Navbar({ user, onLogout, theme, onToggleTheme }) {
  const initial = (user?.name || "U").charAt(0).toUpperCase();
  const isDark = theme === "dark";

  return (
    <header className="sticky top-0 z-40 bg-white/90 dark:bg-slate-900/90 backdrop-blur-md border-b border-slate-200/80 dark:border-slate-800 shadow-xs transition-colors">
      <div className="max-w-[1440px] mx-auto px-5 py-2.5 flex items-center justify-between gap-3">
        {/* Brand */}
        <div className="flex items-center gap-2.5">
          <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-indigo-600 via-violet-600 to-fuchsia-600 text-white font-extrabold text-sm flex items-center justify-center shadow-md shadow-indigo-500/25">
            VS
          </div>
          <div>
            <div className="flex items-center gap-1.5">
              <span className="font-extrabold text-sm tracking-wide text-slate-900 dark:text-white">
                VAAKSETU
              </span>
              <span className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-indigo-50 dark:bg-indigo-500/20 text-indigo-600 dark:text-indigo-300 border border-indigo-200 dark:border-indigo-400/30">
                MuRIL MTL
              </span>
            </div>
            <div className="text-[11px] text-slate-500 dark:text-slate-400">
              Dravidian Code-Mixed Multi-Task NLP
            </div>
          </div>
        </div>

        {/* Theme Switcher, User Profile & Logout */}
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={onToggleTheme}
            title={isDark ? "Switch to Light Mode" : "Switch to Dark Mode"}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 hover:border-indigo-400 text-xs font-bold text-slate-700 dark:text-amber-300 transition cursor-pointer"
          >
            {isDark ? <SunIcon className="w-3.5 h-3.5" /> : <MoonIcon className="w-3.5 h-3.5 text-indigo-600" />}
            <span className="hidden sm:inline">{isDark ? "Light" : "Dark"}</span>
          </button>

          <div className="flex items-center gap-2 pl-1.5 pr-3 py-1 rounded-full bg-slate-50 dark:bg-slate-800/90 border border-slate-200 dark:border-slate-700">
            <div className="w-7 h-7 rounded-full bg-gradient-to-br from-blue-600 to-cyan-500 text-white text-xs font-bold flex items-center justify-center">
              {initial}
            </div>
            <div className="leading-tight">
              <div className="text-xs font-bold text-slate-800 dark:text-slate-100">
                {user?.name || "Researcher"}
              </div>
              <div className="text-[10px] font-semibold text-emerald-600 dark:text-emerald-400 flex items-center gap-1">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
                Signed In
              </div>
            </div>
          </div>

          <button
            type="button"
            onClick={onLogout}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 hover:bg-rose-50 dark:hover:bg-rose-500/20 hover:text-rose-600 dark:hover:text-rose-300 hover:border-rose-200 text-xs font-semibold text-slate-700 dark:text-slate-200 transition cursor-pointer"
          >
            <LogoutIcon className="w-3.5 h-3.5" />
            <span>Logout</span>
          </button>
        </div>
      </div>
    </header>
  );
}
