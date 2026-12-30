import React, { useEffect, useState } from "react";
import {
  fetchBenchmarks,
  rerunBenchmarks,
  runBackTranslation,
  runCrossLingualTransfer,
  trainMtlModel,
} from "../utils/nlpClient.js";
import { BenchmarkGroupedChart } from "./Charts.jsx";

const DEFAULT_MATRIX = [
  {
    run_name: "VaakSetu MTL (google/muril-base-cased + GradNorm)",
    backbone: "google/muril-base-cased",
    task_mode: "MTL (3-Task)",
    language_scope: "All Dravidian",
    sentiment_macro_f1: 0.8217,
    offensive_macro_f1: 1.0,
    emotion_macro_f1: 0.642,
    overall_macro_f1: 0.8212,
  },
  {
    run_name: "VaakSetu MTL (ai4bharat/indic-bert)",
    backbone: "ai4bharat/indic-bert",
    task_mode: "MTL (3-Task)",
    language_scope: "All Dravidian",
    sentiment_macro_f1: 0.805,
    offensive_macro_f1: 0.96,
    emotion_macro_f1: 0.59,
    overall_macro_f1: 0.785,
  },
  {
    run_name: "XLM-R Baseline (xlm-roberta-base Single-Task)",
    backbone: "xlm-roberta-base",
    task_mode: "Single-Task",
    language_scope: "All Dravidian",
    sentiment_macro_f1: 0.7185,
    offensive_macro_f1: 0.9524,
    emotion_macro_f1: 0.552,
    overall_macro_f1: 0.741,
  },
];

export default function BenchmarksTab() {
  const [runs, setRuns] = useState(DEFAULT_MATRIX);
  const [rerunning, setRerunning] = useState(false);

  // FR-03 Back-Translation state
  const [augLoading, setAugLoading] = useState(false);
  const [augResult, setAugResult] = useState(null);

  // FR-04 Cross-Lingual state
  const [targetLang, setTargetLang] = useState("Kannada");
  const [xlLoading, setXlLoading] = useState(false);
  const [xlResult, setXlResult] = useState(null);

  // MTL Weight Lab state
  const [alpha, setAlpha] = useState(1.0);
  const [beta, setBeta] = useState(0.9);
  const [gamma, setGamma] = useState(1.1);
  const [gradnorm, setGradnorm] = useState(true);
  const [trainLoading, setTrainLoading] = useState(false);
  const [trainMsg, setTrainMsg] = useState("");

  useEffect(() => {
    fetchBenchmarks().then((serverRuns) => {
      if (serverRuns && serverRuns.length > 0) {
        setRuns(serverRuns);
      }
    });
  }, []);

  const handleRerunSuite = async () => {
    setRerunning(true);
    try {
      const res = await rerunBenchmarks();
      if (res.runs?.length) setRuns(res.runs);
    } catch (err) {
      alert(err.message);
    } finally {
      setRerunning(false);
    }
  };

  const handleAugment = async () => {
    setAugLoading(true);
    try {
      const res = await runBackTranslation(["Kannada", "Malayalam"], 2);
      setAugResult(res);
    } catch (err) {
      alert(err.message);
    } finally {
      setAugLoading(false);
    }
  };

  const handleCrossLingual = async () => {
    setXlLoading(true);
    try {
      const res = await runCrossLingualTransfer(targetLang);
      setXlResult(res);
    } catch (err) {
      alert(err.message);
    } finally {
      setXlLoading(false);
    }
  };

  const handleTrainMtl = async () => {
    setTrainLoading(true);
    setTrainMsg("Training PyTorch MTL model...");
    try {
      const res = await trainMtlModel({ alpha, beta, gamma, use_gradnorm: gradnorm, epochs: 12 });
      const m = res.metrics;
      setTrainMsg(
        `Trained! Test Macro-F1 → Sentiment: ${m.sentiment_macro_f1}, Offensive: ${m.offensive_macro_f1}, Emotion: ${m.emotion_macro_f1}`
      );
    } catch (err) {
      setTrainMsg(err.message);
    } finally {
      setTrainLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* SRS Target Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="vs-card-hover bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 border-t-4 border-t-emerald-500 p-4 shadow-xs">
          <div className="text-[11px] font-bold text-slate-500 dark:text-slate-400 uppercase">SENTIMENT MACRO-F1 TARGET</div>
          <div className="text-2xl font-extrabold text-emerald-600 dark:text-emerald-400 mt-1">&gt; 0.65</div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">DravidianCodeMix SemEval-2022</div>
        </div>
        <div className="vs-card-hover bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 border-t-4 border-t-indigo-500 p-4 shadow-xs">
          <div className="text-[11px] font-bold text-slate-500 dark:text-slate-400 uppercase">EMOTION MACRO-F1 TARGET</div>
          <div className="text-2xl font-extrabold text-indigo-600 dark:text-indigo-400 mt-1">&gt; 0.55</div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">6-Class Emotion Recognition</div>
        </div>
        <div className="vs-card-hover bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 border-t-4 border-t-cyan-500 p-4 shadow-xs">
          <div className="text-[11px] font-bold text-slate-500 dark:text-slate-400 uppercase">SINGLE POST LATENCY</div>
          <div className="text-2xl font-extrabold text-cyan-600 dark:text-cyan-400 mt-1">&lt; 500 ms</div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">Shared-Encoder 1-Pass MTL</div>
        </div>
        <div className="vs-card-hover bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 border-t-4 border-t-amber-500 p-4 shadow-xs">
          <div className="text-[11px] font-bold text-slate-500 dark:text-slate-400 uppercase">STREAM THROUGHPUT</div>
          <div className="text-2xl font-extrabold text-amber-600 dark:text-amber-400 mt-1">&gt; 50 / min</div>
          <div className="text-xs text-slate-500 dark:text-slate-400 mt-1">30-Second Dashboard Refresh</div>
        </div>
      </div>

      {/* Interactive Cross-Lingual Transfer (FR-04) & 2x Back-Translation Augmentation (FR-03) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* FR-04 Cross-Lingual Transfer */}
        <div className="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-5 shadow-xs space-y-4">
          <div className="flex items-start justify-between gap-3 flex-wrap">
            <div>
              <span className="text-[10px] font-bold px-2.5 py-0.5 rounded-full bg-indigo-50 dark:bg-indigo-500/20 text-indigo-700 dark:text-indigo-300 border border-indigo-200 dark:border-indigo-400/30 uppercase">
                FR-04 • Cross-Lingual Transfer
              </span>
              <h3 className="text-base font-bold text-slate-900 dark:text-white mt-1.5">
                Zero-Shot vs 32-Shot Few-Shot Evaluation
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Evaluate a Telugu-trained MTL model directly (0-shot) and after 32-shot fine-tuning on low-resource languages.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5 flex-wrap">
            <select
              value={targetLang}
              onChange={(e) => setTargetLang(e.target.value)}
              className="px-3 py-2 rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-xs font-semibold text-slate-700 dark:text-slate-200 outline-none"
            >
              <option value="Kannada">Telugu → Kannada</option>
              <option value="Malayalam">Telugu → Malayalam</option>
              <option value="Tamil">Telugu → Tamil</option>
            </select>

            <button
              type="button"
              disabled={xlLoading}
              onClick={handleCrossLingual}
              className="px-4 py-2 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:brightness-110 text-white text-xs font-bold shadow-sm cursor-pointer disabled:opacity-60"
            >
              {xlLoading ? "⏳ Running Transfer..." : "🔀 Run Zero-Shot vs 32-Shot"}
            </button>
          </div>

          {xlResult ? (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
              <div className="p-3.5 rounded-xl bg-slate-50 dark:bg-slate-800/80 border border-slate-200 dark:border-slate-700">
                <div className="text-[11px] font-bold text-slate-500 dark:text-slate-400 uppercase">
                  Zero-Shot (Telugu → {xlResult.target_language})
                </div>
                <div className="mt-2 space-y-1 text-xs font-semibold text-slate-700 dark:text-slate-200">
                  <div>Sentiment Macro-F1: <b className="text-indigo-600 dark:text-indigo-400">{xlResult.zero_shot.sentiment_macro_f1}</b></div>
                  <div>Offensive Macro-F1: <b className="text-blue-600 dark:text-blue-400">{xlResult.zero_shot.offensive_macro_f1}</b></div>
                  <div>Emotion Macro-F1: <b className="text-amber-600 dark:text-amber-400">{xlResult.zero_shot.emotion_macro_f1}</b></div>
                </div>
              </div>

              <div className="p-3.5 rounded-xl bg-emerald-50/70 dark:bg-emerald-500/10 border border-emerald-200 dark:border-emerald-500/30">
                <div className="text-[11px] font-bold text-emerald-700 dark:text-emerald-300 uppercase">
                  {xlResult.few_shot_examples_used}-Shot Fine-Tuned
                </div>
                <div className="mt-2 space-y-1 text-xs font-semibold text-slate-800 dark:text-slate-100">
                  <div>
                    Sentiment Macro-F1: <b className="text-emerald-600 dark:text-emerald-400">{xlResult.few_shot_32.sentiment_macro_f1}</b>{" "}
                    <span className="text-[10px] text-slate-500">({xlResult.sentiment_gain >= 0 ? "+" : ""}{xlResult.sentiment_gain})</span>
                  </div>
                  <div>Offensive Macro-F1: <b className="text-blue-600 dark:text-blue-400">{xlResult.few_shot_32.offensive_macro_f1}</b></div>
                  <div>
                    Emotion Macro-F1: <b className="text-amber-600 dark:text-amber-400">{xlResult.few_shot_32.emotion_macro_f1}</b>{" "}
                    <span className="text-[10px] text-slate-500">({xlResult.emotion_gain >= 0 ? "+" : ""}{xlResult.emotion_gain})</span>
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div className="p-4 rounded-xl bg-slate-50 dark:bg-slate-800/50 border border-dashed border-slate-200 dark:border-slate-700 text-xs text-slate-500 dark:text-slate-400">
              Click <strong>"Run Zero-Shot vs 32-Shot"</strong> to execute live PyTorch cross-lingual transfer and measure Macro-F1 gains.
            </div>
          )}
        </div>

        {/* FR-03 2x Back-Translation Augmentation */}
        <div className="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-5 shadow-xs space-y-4">
          <div>
            <span className="text-[10px] font-bold px-2.5 py-0.5 rounded-full bg-emerald-50 dark:bg-emerald-500/20 text-emerald-700 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-400/30 uppercase">
              FR-03 • IndicTrans2 Back-Translation
            </span>
            <h3 className="text-base font-bold text-slate-900 dark:text-white mt-1.5">
              2x Low-Resource Synthetic Data Augmentation
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Generates 2x synthetic training samples for Kannada &amp; Malayalam, tagged <code className="font-mono">is_augmented=True</code> and strictly excluded from eval sets.
            </p>
          </div>

          <div className="flex items-center gap-3 flex-wrap">
            <button
              type="button"
              disabled={augLoading}
              onClick={handleAugment}
              className="px-4 py-2 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-500 hover:brightness-110 text-white text-xs font-bold shadow-sm cursor-pointer disabled:opacity-60"
            >
              {augLoading ? "⏳ Generating 2x Samples..." : "🧬 Generate 2x Synthetic (Kn + Ml)"}
            </button>
            {augResult && (
              <span className="text-xs font-bold text-emerald-600 dark:text-emerald-400">
                Generated {augResult.generated} synthetic rows from {augResult.original_count} originals ({augResult.inserted} newly saved)
              </span>
            )}
          </div>

          {augResult?.samples?.length > 0 ? (
            <div className="space-y-2 max-h-48 overflow-y-auto pr-1">
              {augResult.samples.map((s, idx) => (
                <div key={idx} className="p-2.5 rounded-xl bg-slate-50 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700 text-xs">
                  <div className="flex items-center justify-between text-[10px] font-bold text-indigo-600 dark:text-indigo-400 mb-1">
                    <span>{s.language} • {s.sentiment} / {s.emotion}</span>
                    <span className="text-emerald-600 dark:text-emerald-400">is_augmented=True (train only)</span>
                  </div>
                  <div className="text-slate-500 dark:text-slate-400"><b>Orig:</b> {s.original}</div>
                  <div className="text-slate-800 dark:text-slate-100 mt-0.5"><b>2x Syn:</b> {s.synthetic_v1}</div>
                </div>
              ))}
            </div>
          ) : (
            <div className="p-4 rounded-xl bg-slate-50 dark:bg-slate-800/50 border border-dashed border-slate-200 dark:border-slate-700 text-xs text-slate-500 dark:text-slate-400">
              Click <strong>"Generate 2x Synthetic (Kn + Ml)"</strong> to inspect back-translated Kannada and Malayalam paraphrases.
            </div>
          )}
        </div>
      </div>

      {/* Benchmark Chart + Live MTL Loss Weighting Lab */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-5 shadow-xs">
          <div className="flex items-center justify-between gap-2 mb-3 flex-wrap">
            <div>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                Macro-F1 Comparison (Sentiment • Offensive • Emotion)
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Green dashed line marks Sentiment NFR threshold (0.65).
              </p>
            </div>
            <button
              type="button"
              disabled={rerunning}
              onClick={handleRerunSuite}
              className="px-3.5 py-1.5 rounded-xl bg-indigo-50 dark:bg-indigo-500/20 border border-indigo-200 dark:border-indigo-400/30 text-indigo-700 dark:text-indigo-300 text-xs font-bold cursor-pointer"
            >
              {rerunning ? "⏳ Evaluating..." : "🔁 Re-run Benchmark Suite"}
            </button>
          </div>
          <BenchmarkGroupedChart runs={runs} />
        </div>

        <div className="lg:col-span-5 bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-5 shadow-xs space-y-3">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">
            Live MTL Loss Weighting Lab (α · Sent + β · Off + γ · Emo)
          </h3>
          <div className="space-y-2.5 text-xs font-semibold text-slate-700 dark:text-slate-200">
            <label className="block">
              α (Sentiment): <b className="text-emerald-600 dark:text-emerald-400">{alpha.toFixed(1)}</b>
              <input type="range" min="0.2" max="2.0" step="0.1" value={alpha} onChange={(e) => setAlpha(Number(e.target.value))} className="w-full accent-indigo-600" />
            </label>
            <label className="block">
              β (Offensive): <b className="text-blue-600 dark:text-blue-400">{beta.toFixed(1)}</b>
              <input type="range" min="0.2" max="2.0" step="0.1" value={beta} onChange={(e) => setBeta(Number(e.target.value))} className="w-full accent-indigo-600" />
            </label>
            <label className="block">
              γ (Emotion): <b className="text-amber-600 dark:text-amber-400">{gamma.toFixed(1)}</b>
              <input type="range" min="0.2" max="2.0" step="0.1" value={gamma} onChange={(e) => setGamma(Number(e.target.value))} className="w-full accent-indigo-600" />
            </label>
          </div>
          <label className="inline-flex items-center gap-2 text-xs font-semibold text-slate-700 dark:text-slate-300">
            <input type="checkbox" checked={gradnorm} onChange={(e) => setGradnorm(e.target.checked)} className="accent-indigo-600" />
            Enable GradNorm Adaptive Weighting
          </label>
          <div>
            <button
              type="button"
              disabled={trainLoading}
              onClick={handleTrainMtl}
              className="w-full py-2.5 rounded-xl bg-slate-900 dark:bg-indigo-600 hover:opacity-90 text-white text-xs font-bold cursor-pointer disabled:opacity-60"
            >
              {trainLoading ? "⏳ Training PyTorch MTL..." : "🏋️ Train & Reload Live Model"}
            </button>
          </div>
          {trainMsg && <div className="text-xs font-medium text-emerald-600 dark:text-emerald-400">{trainMsg}</div>}
        </div>
      </div>

      {/* Ablation Matrix Table */}
      <div className="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 p-5 shadow-xs">
        <div className="mb-3">
          <h2 className="text-lg font-bold text-slate-900 dark:text-white">
            Experimental Ablation &amp; Cross-Lingual Benchmark Matrix
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Comparing MuRIL MTL, IndicBERT MTL, XLM-RoBERTa baseline, Zero-Shot, and 32-Shot cross-lingual transfer.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400 uppercase text-[11px]">
                <th className="py-2.5 px-2">EXPERIMENT</th>
                <th className="py-2.5 px-2">BACKBONE</th>
                <th className="py-2.5 px-2">MODE</th>
                <th className="py-2.5 px-2">SCOPE</th>
                <th className="py-2.5 px-2">SENTIMENT F1</th>
                <th className="py-2.5 px-2">OFFENSIVE F1</th>
                <th className="py-2.5 px-2">EMOTION F1</th>
                <th className="py-2.5 px-2">AVG F1</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {runs.map((r, idx) => (
                <tr key={idx} className="hover:bg-slate-50 dark:hover:bg-slate-800/50">
                  <td className="py-2.5 px-2 font-bold text-slate-900 dark:text-slate-100">{r.run_name}</td>
                  <td className="py-2.5 px-2 text-slate-600 dark:text-slate-400 font-mono text-[11px]">{r.backbone}</td>
                  <td className="py-2.5 px-2">
                    <span className="px-2 py-0.5 rounded-md bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 font-semibold">
                      {r.task_mode}
                    </span>
                  </td>
                  <td className="py-2.5 px-2 text-slate-700 dark:text-slate-300">{r.language_scope}</td>
                  <td className="py-2.5 px-2 font-bold text-emerald-600 dark:text-emerald-400">{Number(r.sentiment_macro_f1).toFixed(4)}</td>
                  <td className="py-2.5 px-2 font-bold text-blue-600 dark:text-blue-400">{Number(r.offensive_macro_f1).toFixed(4)}</td>
                  <td className="py-2.5 px-2 font-bold text-amber-600 dark:text-amber-400">{Number(r.emotion_macro_f1).toFixed(4)}</td>
                  <td className="py-2.5 px-2">
                    <span className="px-2 py-0.5 rounded-md bg-indigo-50 dark:bg-indigo-500/20 text-indigo-700 dark:text-indigo-300 font-bold">
                      {Number(r.overall_macro_f1).toFixed(4)}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
