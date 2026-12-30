import React, { useCallback, useEffect, useState } from "react";
import AuthScreen from "./components/AuthScreen.jsx";
import Navbar from "./components/Navbar.jsx";
import Sidebar from "./components/Sidebar.jsx";
import OverviewTab from "./components/OverviewTab.jsx";
import StudioTab from "./components/StudioTab.jsx";
import AnalyticsTab from "./components/AnalyticsTab.jsx";
import HistoryTab from "./components/HistoryTab.jsx";
import StreamTab from "./components/StreamTab.jsx";
import BenchmarksTab from "./components/BenchmarksTab.jsx";
import { analyzePost, fetchUserAnalyses } from "./utils/nlpClient.js";

const SESSION_KEY = "vaaksetu_active_user";
const EXIT_FLAG_KEY = "vaaksetu_exited";
const THEME_KEY = "vaaksetu_theme";

function loadActiveSession() {
  try {
    // Clear any legacy persistent session from localStorage
    localStorage.removeItem(SESSION_KEY);
    const navType = performance.getEntriesByType?.("navigation")?.[0]?.type;
    const exited = sessionStorage.getItem(EXIT_FLAG_KEY) === "1";
    sessionStorage.removeItem(EXIT_FLAG_KEY);

    // Auto-logout if the user navigated away or reopened a closed tab (keep active on in-page reload)
    if (exited && navType !== "reload") {
      sessionStorage.removeItem(SESSION_KEY);
      return null;
    }
    const raw = sessionStorage.getItem(SESSION_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch (_) {
    return null;
  }
}

export default function App() {
  const [user, setUser] = useState(loadActiveSession);
  const [theme, setTheme] = useState(() => localStorage.getItem(THEME_KEY) || "dark");
  const [activeTab, setActiveTab] = useState("overview");
  const [records, setRecords] = useState([]);

  // Studio shared state
  const [studioText, setStudioText] = useState("hey bagunava");
  const [langHint, setLangHint] = useState("auto");
  const [backbone, setBackbone] = useState("muril");
  const [lastResult, setLastResult] = useState(null);

  useEffect(() => {
    const isDark = theme === "dark";
    document.documentElement.classList.toggle("dark", isDark);
    localStorage.setItem(THEME_KEY, theme);
  }, [theme]);

  const toggleTheme = () => setTheme((t) => (t === "dark" ? "light" : "dark"));

  const loadRecords = useCallback(async () => {
    if (!user?.email) return;
    const rows = await fetchUserAnalyses(user.email);
    setRecords((rows || []).filter((r) => r.source_type !== "stream"));
  }, [user?.email]);

  useEffect(() => {
    if (user?.email) {
      loadRecords();
    } else {
      setRecords([]);
    }
  }, [user?.email, loadRecords]);

  const handleAuthSuccess = (signedUser) => {
    localStorage.removeItem(SESSION_KEY);
    sessionStorage.removeItem(EXIT_FLAG_KEY);
    sessionStorage.setItem(SESSION_KEY, JSON.stringify(signedUser));
    setUser(signedUser);
    setTheme("dark");
    setActiveTab("overview");
  };

  const handleUserUpdated = (updated) => {
    sessionStorage.setItem(SESSION_KEY, JSON.stringify(updated));
    setUser(updated);
  };

  const handleLogout = useCallback(() => {
    localStorage.removeItem(SESSION_KEY);
    sessionStorage.removeItem(SESSION_KEY);
    sessionStorage.removeItem(EXIT_FLAG_KEY);
    setUser(null);
    setLastResult(null);
  }, []);

  useEffect(() => {
    if (!user) return undefined;
    const markPageExit = () => {
      sessionStorage.setItem(EXIT_FLAG_KEY, "1");
    };
    const handlePageShow = (event) => {
      if (event.persisted || sessionStorage.getItem(EXIT_FLAG_KEY) === "1") {
        handleLogout();
      }
    };
    window.addEventListener("pagehide", markPageExit);
    window.addEventListener("pageshow", handlePageShow);
    return () => {
      window.removeEventListener("pagehide", markPageExit);
      window.removeEventListener("pageshow", handlePageShow);
    };
  }, [user, handleLogout]);

  const handleRunSample = async (sample) => {
    setActiveTab("studio");
    setLangHint(sample.lang);
    setStudioText(sample.text);
    const res = await analyzePost({
      user_email: user.email,
      text: sample.text,
      source_type: "text",
      language_hint: sample.lang,
      backbone,
      save: true,
    });
    setLastResult(res);
    loadRecords();
  };

  if (!user) {
    return <AuthScreen onAuthSuccess={handleAuthSuccess} />;
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 via-indigo-50/30 to-cyan-50/30 dark:from-[#070b14] dark:via-[#0b1120] dark:to-[#091522] text-slate-900 dark:text-slate-100 transition-colors">
      <Navbar user={user} onLogout={handleLogout} theme={theme} onToggleTheme={toggleTheme} />

      <div className="max-w-[1440px] mx-auto px-4 sm:px-5 py-6 flex flex-col lg:flex-row gap-6 items-start">
        <Sidebar
          activeTab={activeTab}
          setActiveTab={setActiveTab}
          userRecordCount={records.length}
        />

        <main className="flex-1 min-w-0 w-full">
          <div key={activeTab} className="vs-fade-in">
          {activeTab === "overview" && (
            <OverviewTab
              user={user}
              onUserUpdated={handleUserUpdated}
              records={records}
              onLaunchStudio={() => setActiveTab("studio")}
              onRunSample={handleRunSample}
              onOpenHistory={() => setActiveTab("history")}
            />
          )}

          {activeTab === "studio" && (
            <StudioTab
              user={user}
              text={studioText}
              setText={setStudioText}
              langHint={langHint}
              setLangHint={setLangHint}
              backbone={backbone}
              setBackbone={setBackbone}
              lastResult={lastResult}
              setLastResult={setLastResult}
              onRecordSaved={loadRecords}
            />
          )}

          {activeTab === "analytics" && <AnalyticsTab records={records} />}

          {activeTab === "history" && (
            <HistoryTab user={user} records={records} onRefresh={loadRecords} />
          )}

          {activeTab === "stream" && (
            <StreamTab user={user} onRecordSaved={loadRecords} />
          )}

          {activeTab === "benchmarks" && <BenchmarksTab />}
          </div>
        </main>
      </div>
    </div>
  );
}
