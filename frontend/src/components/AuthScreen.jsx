import React, { useState } from "react";
import {
  EyeIcon,
  EyeOffIcon,
  LockIcon,
  LoginIcon,
  MailIcon,
  ShieldCheckIcon,
  SparklesIcon,
  UserIcon,
  UserPlusIcon,
} from "./Icons.jsx";
import { loginUser, registerUser } from "../utils/nlpClient.js";

export default function AuthScreen({ onAuthSuccess }) {
  const [mode, setMode] = useState("login");
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPw, setConfirmPw] = useState("");
  const [showPw, setShowPw] = useState(false);
  const [showConfirmPw, setShowConfirmPw] = useState(false);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  const handleSubmit = async (e) => {
    e.preventDefault();
    setErrorMsg("");
    if (mode === "register") {
      if (!fullName.trim()) {
        setErrorMsg("Please enter your full name.");
        return;
      }
      if (password.length < 4) {
        setErrorMsg("Password must be at least 4 characters.");
        return;
      }
      if (password !== confirmPw) {
        setErrorMsg("Passwords do not match.");
        return;
      }
    }

    setLoading(true);
    try {
      const res =
        mode === "login"
          ? await loginUser({ email, password })
          : await registerUser({ full_name: fullName, email, password });
      onAuthSuccess(res.user);
    } catch (err) {
      setErrorMsg(err.message || "Authentication failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#070b14] bg-dot-grid relative overflow-hidden flex items-center justify-center px-4 py-10 text-white">
      {/* Ambient Indigo & Cyan Corner Glow Blurs */}
      <div className="pointer-events-none absolute -top-28 -left-24 w-96 h-96 rounded-full bg-indigo-600/25 blur-3xl" />
      <div className="pointer-events-none absolute -bottom-28 -right-24 w-96 h-96 rounded-full bg-cyan-500/20 blur-3xl" />

      <div className="relative z-10 w-full max-w-md flex flex-col items-center">
        {/* Top Pill Badge */}
        <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-indigo-500/10 border border-indigo-400/25 text-indigo-300 text-[11px] font-bold tracking-wider uppercase mb-4">
          <SparklesIcon className="w-3.5 h-3.5 text-indigo-400" />
          <span>MURIL • INDICBERT SHARED-ENCODER MTL</span>
        </div>

        {/* Brand Title */}
        <h1 className="text-4xl font-black tracking-wide mb-2">
          <span className="text-white">VAAK</span>
          <span className="bg-gradient-to-r from-indigo-400 via-violet-400 to-cyan-400 bg-clip-text text-transparent">
            SETU
          </span>
        </h1>

        <p className="text-center text-sm text-slate-400 mb-6 leading-relaxed">
          Code-Mixed Sentiment, Offensive &amp; Emotion Intelligence for
          <br />
          <span className="text-slate-200 font-medium">తెలుగు • தமிழ் • ಕನ್ನಡ • മലയാളം</span>
        </p>

        {/* Glassmorphic Card */}
        <div className="w-full bg-slate-900/85 backdrop-blur-xl rounded-3xl border border-slate-800/90 shadow-2xl p-6">
          {/* Segmented Pill Switcher */}
          <div className="grid grid-cols-2 gap-1.5 p-1 rounded-2xl bg-slate-950/80 border border-slate-800/80 mb-5">
            <button
              type="button"
              onClick={() => {
                setMode("login");
                setErrorMsg("");
              }}
              className={`flex items-center justify-center gap-2 py-2.5 rounded-xl text-sm font-semibold transition-all cursor-pointer ${
                mode === "login"
                  ? "bg-gradient-to-r from-indigo-600 to-violet-600 text-white shadow-lg shadow-indigo-500/25"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <LoginIcon className="w-4 h-4" />
              <span>Login</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setMode("register");
                setErrorMsg("");
              }}
              className={`flex items-center justify-center gap-2 py-2.5 rounded-xl text-sm font-semibold transition-all cursor-pointer ${
                mode === "register"
                  ? "bg-gradient-to-r from-indigo-600 to-violet-600 text-white shadow-lg shadow-indigo-500/25"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <UserPlusIcon className="w-4 h-4" />
              <span>Register</span>
            </button>
          </div>

          {/* Card Header */}
          <div className="flex items-start justify-between gap-3 mb-5">
            <div>
              <h2 className="text-lg font-bold text-white">
                {mode === "login" ? "Welcome Back" : "Create Account"}
              </h2>
              <p className="text-xs text-slate-400 mt-0.5 leading-relaxed">
                {mode === "login"
                  ? "Sign in with your registered email and password to open your dashboard."
                  : "Create your VAAKSETU workspace for Dravidian code-mixed NLP analytics."}
              </p>
            </div>
            <div className="w-10 h-10 rounded-xl bg-indigo-500/15 border border-indigo-400/25 flex items-center justify-center text-indigo-300 shrink-0">
              <ShieldCheckIcon className="w-5 h-5" />
            </div>
          </div>

          {errorMsg && (
            <div className="mb-4 px-3.5 py-2.5 rounded-xl bg-rose-500/15 border border-rose-500/35 text-rose-300 text-xs font-medium">
              {errorMsg}
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-3.5">
            {mode === "register" && (
              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1.5">
                  Full Name
                </label>
                <div className="flex items-center gap-2.5 bg-slate-950/80 border border-slate-800 rounded-2xl px-3.5 py-2.5 focus-within:border-indigo-500 transition">
                  <UserIcon className="w-4 h-4 text-slate-500 shrink-0" />
                  <input
                    type="text"
                    required
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder="Dhanush"
                    className="w-full bg-transparent text-sm text-white placeholder-slate-500 outline-none"
                  />
                </div>
              </div>
            )}

            <div>
              <label className="block text-xs font-semibold text-slate-300 mb-1.5">
                Email Address
              </label>
              <div className="flex items-center gap-2.5 bg-slate-950/80 border border-slate-800 rounded-2xl px-3.5 py-2.5 focus-within:border-indigo-500 transition">
                <MailIcon className="w-4 h-4 text-slate-500 shrink-0" />
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="student@gmail.com"
                  className="w-full bg-transparent text-sm text-white placeholder-slate-500 outline-none"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-300 mb-1.5">
                Password
              </label>
              <div className="flex items-center gap-2.5 bg-slate-950/80 border border-slate-800 rounded-2xl px-3.5 py-2.5 focus-within:border-indigo-500 transition">
                <LockIcon className="w-4 h-4 text-slate-500 shrink-0" />
                <input
                  type={showPw ? "text" : "password"}
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter your password"
                  className="w-full bg-transparent text-sm text-white placeholder-slate-500 outline-none"
                />
                <button
                  type="button"
                  onClick={() => setShowPw((v) => !v)}
                  className="text-slate-400 hover:text-slate-200 cursor-pointer"
                  aria-label="Toggle password visibility"
                >
                  {showPw ? <EyeOffIcon className="w-4 h-4" /> : <EyeIcon className="w-4 h-4" />}
                </button>
              </div>
            </div>

            {mode === "register" && (
              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1.5">
                  Confirm Password
                </label>
                <div className="flex items-center gap-2.5 bg-slate-950/80 border border-slate-800 rounded-2xl px-3.5 py-2.5 focus-within:border-indigo-500 transition">
                  <LockIcon className="w-4 h-4 text-slate-500 shrink-0" />
                  <input
                    type={showConfirmPw ? "text" : "password"}
                    required
                    value={confirmPw}
                    onChange={(e) => setConfirmPw(e.target.value)}
                    placeholder="Re-enter your password"
                    className="w-full bg-transparent text-sm text-white placeholder-slate-500 outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => setShowConfirmPw((v) => !v)}
                    className="text-slate-400 hover:text-slate-200 cursor-pointer"
                    aria-label="Toggle confirm password visibility"
                  >
                    {showConfirmPw ? <EyeOffIcon className="w-4 h-4" /> : <EyeIcon className="w-4 h-4" />}
                  </button>
                </div>
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="w-full mt-2 py-3 rounded-2xl bg-gradient-to-r from-indigo-600 via-violet-600 to-indigo-600 hover:brightness-110 text-white font-bold text-sm shadow-lg shadow-indigo-600/30 flex items-center justify-center gap-2 transition cursor-pointer disabled:opacity-60"
            >
              {mode === "login" ? <LoginIcon className="w-4 h-4" /> : <UserPlusIcon className="w-4 h-4" />}
              <span>
                {loading
                  ? "Authenticating..."
                  : mode === "login"
                  ? "Sign In to VAAKSETU"
                  : "Create Account & Continue"}
              </span>
            </button>
          </form>
        </div>

        <p className="text-[11px] text-slate-500 mt-5 text-center">
          Supports Telugu, Tamil, Kannada &amp; Malayalam • Native &amp; Romanized Scripts
        </p>
      </div>
    </div>
  );
}
