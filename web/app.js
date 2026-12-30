/* VaakSetu Interactive SPA Controller */
(function () {
  "use strict";

  const state = {
    user: null,
    activeTab: "overview",
    inputMode: "text",
    streamRunning: false,
    streamPollTimer: null,
    countdownTimer: null,
    countdownSec: 30,
    lastResult: null,
    historyCache: [],
  };

  const COLORS = {
    Positive: "#10b981",
    Negative: "#ef4444",
    Neutral: "#64748b",
    "Mixed-Feelings": "#f59e0b",
    Joy: "#10b981",
    Anger: "#ef4444",
    Sadness: "#3b82f6",
    Fear: "#8b5cf6",
    Surprise: "#f59e0b",
    Disgust: "#ec4899",
  };

  function $(id) {
    return document.getElementById(id);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      credentials: "same-origin",
      ...opts,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `Request failed (${res.status})`);
    }
    return data;
  }

  // ==================== AUTHENTICATION ====================
  function showAuthAlert(msg, kind = "error") {
    const el = $("auth-alert");
    el.textContent = msg;
    el.className = `auth-alert ${kind}`;
  }

  function clearAuthAlert() {
    $("auth-alert").className = "auth-alert hidden";
  }

  function switchAuthMode(mode) {
    clearAuthAlert();
    const isLogin = mode === "login";
    $("auth-tab-login").classList.toggle("active", isLogin);
    $("auth-tab-register").classList.toggle("active", !isLogin);
    $("login-form").classList.toggle("hidden", !isLogin);
    $("register-form").classList.toggle("hidden", isLogin);
  }

  function setSignedInUser(user) {
    state.user = user;
    if (!user) {
      $("auth-screen").classList.remove("hidden");
      $("app-shell").classList.add("hidden");
      stopStreamTimers();
      return;
    }
    $("auth-screen").classList.add("hidden");
    $("app-shell").classList.remove("hidden");
    const name = user.full_name || "Researcher";
    $("nav-user-name").textContent = name;
    $("hero-user-name").textContent = name;
    $("nav-avatar").textContent = name.charAt(0).toUpperCase();
    switchTab("overview");
  }

  async function bootstrapAuth() {
    try {
      const me = await api("/api/auth/me");
      if (me.authenticated && me.user) {
        setSignedInUser(me.user);
        return;
      }
    } catch (_) {
      // Not signed in yet
    }
    setSignedInUser(null);
  }

  // ==================== TAB NAVIGATION ====================
  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });

    if (tabName === "overview") loadOverview();
    if (tabName === "analytics") loadAnalytics();
    if (tabName === "history") loadHistory();
    if (tabName === "stream") loadStreamMonitor();
    if (tabName === "benchmarks") loadBenchmarks();
  }

  // ==================== OVERVIEW ====================
  async function loadOverview() {
    try {
      const [userAna, hist] = await Promise.all([
        api("/api/analytics?scope=user&limit=250"),
        api("/api/history?limit=5"),
      ]);
      $("kpi-total-analyses").textContent = userAna.total_posts;
      $("kpi-off-rate").textContent = `${userAna.offensive_rate_pct.toFixed(1)}%`;

      const sentEntries = Object.entries(userAna.sentiment_distribution || {});
      const topSent = sentEntries.sort((a, b) => b[1] - a[1])[0];
      $("kpi-dom-sentiment").textContent = topSent && topSent[1] > 0 ? topSent[0] : "—";

      const lc = userAna.language_counts || {};
      $("cov-te").textContent = lc.Telugu || 0;
      $("cov-ta").textContent = lc.Tamil || 0;
      $("cov-kn").textContent = lc.Kannada || 0;
      $("cov-ml").textContent = lc.Malayalam || 0;

      const listEl = $("overview-recent-list");
      const posts = hist.posts || [];
      if (!posts.length) {
        listEl.innerHTML = `
          <div class="empty-box">
            <div style="font-size:1.6rem;margin-bottom:6px;">✦</div>
            <strong>No analyses recorded yet</strong>
            <p class="card-hint" style="margin-top:4px;">Analyze a Dravidian code-mixed post via text, microphone voice input, or audio upload to populate your live metrics.</p>
            <button id="btn-empty-analyze" class="btn-primary-gradient" type="button">Analyze First Post</button>
          </div>
        `;
        const btn = $("btn-empty-analyze");
        if (btn) btn.addEventListener("click", () => switchTab("studio"));
      } else {
        listEl.innerHTML = posts
          .map(
            (p) => `
            <div class="stream-post-card" style="margin-bottom:8px;">
              <div class="history-meta">
                <span class="badge-pill badge-indigo">${escapeHtml(p.language)}</span>
                <span>${escapeHtml((p.created_at || "").slice(0, 19).replace("T", " "))}</span>
              </div>
              <div class="history-text">${escapeHtml(p.original_text)}</div>
              <div class="history-badges">
                ${sentimentBadge(p.sentiment_label, p.sentiment_confidence)}
                ${offensiveBadge(p.offensive_label)}
                ${emotionBadge(p.emotion_label, p.emotion_confidence)}
              </div>
            </div>`
          )
          .join("");
      }
    } catch (err) {
      console.error("Overview load failed:", err);
    }
  }

  // ==================== BADGES & PROB BARS ====================
  function sentimentBadge(label, conf) {
    const cls =
      label === "Positive"
        ? "badge-green"
        : label === "Negative"
        ? "badge-red"
        : label === "Mixed-Feelings"
        ? "badge-amber"
        : "badge-slate";
    const pct = conf != null ? ` (${Math.round(conf * 100)}%)` : "";
    return `<span class="badge-pill ${cls}">Sentiment: ${escapeHtml(label)}${pct}</span>`;
  }

  function offensiveBadge(label) {
    const cls = label === "Offensive" ? "badge-red" : "badge-slate";
    return `<span class="badge-pill ${cls}">${escapeHtml(label)}</span>`;
  }

  function emotionBadge(label, conf) {
    const pct = conf != null ? ` (${Math.round(conf * 100)}%)` : "";
    return `<span class="badge-pill badge-amber">Emotion: ${escapeHtml(label)}${pct}</span>`;
  }

  function renderProbBars(container, entries) {
    container.innerHTML = entries
      .map(([lbl, prob, color]) => {
        const pct = (prob * 100).toFixed(1);
        return `
          <div>
            <div class="prob-row-top">
              <span>${escapeHtml(lbl)}</span>
              <span>${pct}%</span>
            </div>
            <div class="prob-track">
              <div class="prob-fill" style="width:${Math.min(100, prob * 100)}%;background:${color};"></div>
            </div>
          </div>`;
      })
      .join("");
  }

  function renderAttentionChips(container, tokens, weights) {
    const maxW = Math.max(...(weights || [1]), 1e-6);
    container.innerHTML = (tokens || [])
      .map((tok, idx) => {
        const w = (weights || [])[idx] || 0;
        const norm = Math.min(1, w / maxW);
        const bgAlpha = (0.08 + norm * 0.72).toFixed(2);
        const textColor = norm > 0.52 ? "#ffffff" : "#1e1b4b";
        return `<span class="attn-chip" style="background:rgba(91, 77, 246, ${bgAlpha});color:${textColor};">
          ${escapeHtml(tok)}
          <small>${w.toFixed(2)}</small>
        </span>`;
      })
      .join("");
  }

  // ==================== MULTIMODAL STUDIO ====================
  function setStudioMode(mode) {
    state.inputMode = mode;
    document.querySelectorAll(".mode-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === mode);
    });
    $("mode-speech-box").classList.toggle("hidden", mode !== "speech");
    $("mode-audio-box").classList.toggle("hidden", mode !== "audio");
    $("mode-csv-box").classList.toggle("hidden", mode !== "csv");
  }

  async function runStudioAnalysis() {
    const text = $("studio-textarea").value.trim();
    if (!text) {
      alert("Please enter a Dravidian code-mixed post to analyze.");
      return;
    }
    const language = $("studio-lang-select").value;
    const btn = $("btn-analyze-studio");
    btn.disabled = true;
    btn.textContent = "⏳ Running MTL Inference...";
    try {
      const res = await api("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          language,
          source: "studio",
          input_mode: state.inputMode,
          save: true,
        }),
      });
      state.lastResult = res;
      renderStudioResult(res);
    } catch (err) {
      alert(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "✦ Analyze Multi-Task NLP";
    }
  }

  function renderStudioResult(res) {
    $("studio-results").classList.remove("hidden");

    // Head A: Sentiment
    const sConf = `${(res.sentiment_confidence * 100).toFixed(1)}%`;
    $("res-sent-conf").textContent = sConf;
    $("res-sent-label").textContent = res.sentiment_label;
    $("res-sent-label").className =
      "head-pred " +
      (res.sentiment_label === "Positive"
        ? "emerald"
        : res.sentiment_label === "Negative"
        ? "rose"
        : res.sentiment_label === "Mixed-Feelings"
        ? "amber"
        : "indigo");

    const sEntries = Object.entries(res.sentiment_probs || {}).map(([k, v]) => [
      k,
      v,
      COLORS[k] || "#64748b",
    ]);
    renderProbBars($("res-sent-bars"), sEntries);

    // Head B: Offensive
    const isOff = res.offensive_label === "Offensive";
    const offConf = isOff ? res.offensive_prob : 1 - res.offensive_prob;
    $("res-off-conf").textContent = `${(offConf * 100).toFixed(1)}%`;
    $("res-off-conf").className = `conf-pill ${isOff ? "rose" : "emerald"}`;
    $("res-off-label").textContent = res.offensive_label;
    $("res-off-label").className = `head-pred ${isOff ? "rose" : "emerald"}`;
    $("res-off-raw").textContent = res.offensive_prob.toFixed(4);
    renderProbBars($("res-off-bars"), [
      ["Not Offensive", 1 - res.offensive_prob, "#10b981"],
      ["Offensive", res.offensive_prob, "#ef4444"],
    ]);

    // Head C: Emotion
    $("res-emo-conf").textContent = `${(res.emotion_confidence * 100).toFixed(1)}%`;
    $("res-emo-label").textContent = res.emotion_label;
    const eEntries = Object.entries(res.emotion_probs || {}).map(([k, v]) => [
      k,
      v,
      COLORS[k] || "#5b4df6",
    ]);
    renderProbBars($("res-emo-bars"), eEntries);

    // Trace & Heatmap
    $("res-latency-pill").textContent = `Latency: ${res.latency_ms} ms`;
    $("res-lang-val").textContent = res.language;
    $("res-script-val").textContent = `${res.primary_script}${res.is_code_mixed ? " (Code-Mixed)" : ""}`;
    $("res-orig-text").textContent = res.original_text;
    $("res-trans-text").textContent = res.transliterated_text;
    renderAttentionChips($("res-attention-strip"), res.tokens, res.attention_weights);
  }

  function setupSpeechCapture() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    let recognition = null;
    let listening = false;
    $("btn-mic-toggle").addEventListener("click", () => {
      if (!SpeechRec) {
        $("mic-status").textContent =
          "Browser Web Speech API is unavailable here. Please type or paste the speech transcript below.";
        return;
      }
      if (listening && recognition) {
        recognition.stop();
        listening = false;
        $("btn-mic-toggle").textContent = "🎙 Start Voice Capture";
        $("mic-status").textContent = "Voice capture stopped.";
        return;
      }
      recognition = new SpeechRec();
      recognition.continuous = false;
      recognition.interimResults = true;
      const langSel = $("studio-lang-select").value;
      const bcp47 = {
        Telugu: "te-IN",
        Tamil: "ta-IN",
        Kannada: "kn-IN",
        Malayalam: "ml-IN",
      };
      recognition.lang = bcp47[langSel] || "en-IN";
      recognition.onresult = (e) => {
        const transcript = Array.from(e.results)
          .map((r) => r[0].transcript)
          .join(" ");
        $("studio-textarea").value = transcript;
      };
      recognition.onerror = (e) => {
        $("mic-status").textContent = `Mic error: ${e.error}`;
      };
      recognition.onend = () => {
        listening = false;
        $("btn-mic-toggle").textContent = "🎙 Start Voice Capture";
      };
      recognition.start();
      listening = true;
      $("btn-mic-toggle").textContent = "⏹ Stop Voice Capture";
      $("mic-status").textContent = `Listening (${recognition.lang})... speak now.`;
    });
  }

  // ==================== SVG CHARTS (ANALYTICS & BENCHMARKS) ====================
  function renderDonutChart(container, legendEl, dist) {
    const entries = Object.entries(dist || {});
    const total = entries.reduce((acc, [, v]) => acc + v, 0);
    if (!total) {
      container.innerHTML = `<div class="helper-note">No posts yet for this filter.</div>`;
      legendEl.innerHTML = "";
      return;
    }
    const size = 180;
    const r = 64;
    const cx = 90;
    const cy = 90;
    const circ = 2 * Math.PI * r;
    let offset = 0;

    const circles = entries
      .filter(([, val]) => val > 0)
      .map(([lbl, val]) => {
        const frac = val / total;
        const dash = frac * circ;
        const color = COLORS[lbl] || "#64748b";
        const seg = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${color}" stroke-width="24"
          stroke-dasharray="${dash} ${circ - dash}" stroke-dashoffset="${-offset}" transform="rotate(-90 ${cx} ${cy})">
          <title>${lbl}: ${val}</title></circle>`;
        offset += dash;
        return seg;
      })
      .join("");

    container.innerHTML = `
      <svg width="${size}" height="${size}" viewBox="0 0 ${size} ${size}">
        <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#f1f5f9" stroke-width="24" />
        ${circles}
        <text x="${cx}" y="${cy - 2}" text-anchor="middle" font-size="18" font-weight="800" fill="#0f172a">${total}</text>
        <text x="${cx}" y="${cy + 14}" text-anchor="middle" font-size="10" fill="#64748b">POSTS</text>
      </svg>`;

    legendEl.innerHTML = entries
      .map(
        ([lbl, val]) =>
          `<span class="legend-item"><i class="legend-dot" style="background:${COLORS[lbl] || "#64748b"};"></i>${lbl}: ${val}</span>`
      )
      .join("");
  }

  function renderLineChart(container, series) {
    if (!series || !series.length) {
      container.innerHTML = `<div class="helper-note">No time-series data yet.</div>`;
      return;
    }
    const w = 310;
    const h = 190;
    const padL = 36;
    const padR = 14;
    const padT = 18;
    const padB = 26;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const pts = series.map((d, i) => {
      const x =
        series.length === 1
          ? padL + plotW / 2
          : padL + (i / (series.length - 1)) * plotW;
      const y = padT + plotH - (Math.min(100, d.offensive_rate_pct) / 100) * plotH;
      return { x, y, val: d.offensive_rate_pct, ts: d.timestamp };
    });

    const poly = pts.map((p) => `${p.x},${p.y}`).join(" ");
    const dots = pts
      .map(
        (p) =>
          `<circle cx="${p.x}" cy="${p.y}" r="4" fill="#ef4444" stroke="#ffffff" stroke-width="1.5"><title>${p.ts}: ${p.val}%</title></circle>`
      )
      .join("");

    container.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" width="100%" height="195">
        <line x1="${padL}" y1="${padT}" x2="${w - padR}" y2="${padT}" stroke="#f1f5f9" />
        <line x1="${padL}" y1="${padT + plotH / 2}" x2="${w - padR}" y2="${padT + plotH / 2}" stroke="#f1f5f9" />
        <line x1="${padL}" y1="${padT + plotH}" x2="${w - padR}" y2="${padT + plotH}" stroke="#e2e8f0" />
        <text x="4" y="${padT + 4}" font-size="10" fill="#64748b">100%</text>
        <text x="8" y="${padT + plotH / 2 + 4}" font-size="10" fill="#64748b">50%</text>
        <text x="12" y="${padT + plotH + 4}" font-size="10" fill="#64748b">0%</text>
        ${pts.length > 1 ? `<polyline fill="none" stroke="#ef4444" stroke-width="2.5" points="${poly}" />` : ""}
        ${dots}
      </svg>`;
  }

  function renderEmotionBarChart(container, dist) {
    const entries = Object.entries(dist || {});
    if (!entries.length) {
      container.innerHTML = `<div class="helper-note">No emotion data yet.</div>`;
      return;
    }
    const maxVal = Math.max(1, ...entries.map(([, v]) => v));
    const w = 320;
    const h = 195;
    const padT = 22;
    const padB = 28;
    const plotH = h - padT - padB;
    const colW = w / entries.length;

    const bars = entries
      .map(([lbl, val], idx) => {
        const barH = Math.max(4, (val / maxVal) * plotH);
        const x = idx * colW + colW * 0.22;
        const bw = colW * 0.56;
        const y = padT + plotH - barH;
        const color = COLORS[lbl] || "#5b4df6";
        return `
          <rect x="${x}" y="${y}" width="${bw}" height="${barH}" rx="4" fill="${color}"></rect>
          <text x="${x + bw / 2}" y="${y - 5}" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a">${val}</text>
          <text x="${x + bw / 2}" y="${h - 8}" text-anchor="middle" font-size="9.5" fill="#475569">${lbl}</text>`;
      })
      .join("");

    container.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="195">${bars}</svg>`;
  }

  async function loadAnalytics() {
    const lang = $("ana-lang-filter").value;
    const scope = $("ana-scope-filter").value;
    const timeframe = $("ana-time-filter").value;
    try {
      const data = await api(
        `/api/analytics?language=${encodeURIComponent(lang)}&scope=${encodeURIComponent(scope)}&timeframe=${encodeURIComponent(timeframe)}&limit=250`
      );
      renderDonutChart($("chart-sentiment-donut"), $("legend-sentiment"), data.sentiment_distribution);
      renderLineChart($("chart-offensive-line"), data.offensive_time_series);
      renderEmotionBarChart($("chart-emotion-bars"), data.emotion_distribution);
      $("ana-total-badge").textContent = `${data.total_posts} posts`;

      const tbody = $("analytics-table-body");
      const rows = data.recent_posts || [];
      tbody.innerHTML = rows.length
        ? rows
            .map(
              (p) => `
            <tr>
              <td><span class="badge-pill badge-indigo">${escapeHtml(p.language)}</span></td>
              <td>${escapeHtml(p.original_text)}</td>
              <td>${escapeHtml(p.sentiment_label)} (${Math.round(p.sentiment_confidence * 100)}%)</td>
              <td>${offensiveBadge(p.offensive_label)}</td>
              <td>${escapeHtml(p.emotion_label)}</td>
              <td>${p.latency_ms} ms</td>
            </tr>`
            )
            .join("")
        : `<tr><td colspan="6" style="text-align:center;color:#64748b;">No posts found for this filter.</td></tr>`;
    } catch (err) {
      console.error("Analytics error:", err);
    }
  }

  // ==================== HISTORY ====================
  async function loadHistory() {
    const lang = $("history-lang-filter").value;
    const search = $("history-search").value.trim();
    try {
      const data = await api(
        `/api/history?language=${encodeURIComponent(lang)}&search=${encodeURIComponent(search)}&limit=150`
      );
      const posts = data.posts || [];
      state.historyCache = posts;
      $("history-subtitle").textContent = `Private user-scoped records stored in SQLite (${posts.length} total).`;

      const listEl = $("history-list");
      if (!posts.length) {
        listEl.innerHTML = `<div class="card empty-box"><strong>No analysis history found</strong><p class="card-hint">Run an analysis in Multimodal Studio to save records to your private history.</p></div>`;
        return;
      }

      listEl.innerHTML = posts
        .map(
          (p) => `
          <div class="history-item">
            <div>
              <div class="history-meta">
                <span class="badge-pill badge-indigo">${escapeHtml(p.language)}</span>
                <span class="badge-pill badge-slate">${escapeHtml((p.input_mode || "TEXT").toUpperCase())}</span>
                <span>${escapeHtml((p.created_at || "").slice(0, 19).replace("T", " "))}</span>
              </div>
              <div class="history-text">${escapeHtml(p.original_text)}</div>
              <div class="history-translit">Normalized / Transliterated: ${escapeHtml(p.transliterated_text)}</div>
              <div class="history-badges">
                ${sentimentBadge(p.sentiment_label, p.sentiment_confidence)}
                ${offensiveBadge(p.offensive_label)}
                ${emotionBadge(p.emotion_label, p.emotion_confidence)}
              </div>
            </div>
            <div class="history-actions">
              <button class="btn-logout btn-details" data-id="${p.id}" type="button">👁 Details</button>
              <button class="btn-danger-soft btn-del-post" data-id="${p.id}" type="button">🗑</button>
            </div>
          </div>`
        )
        .join("");

      listEl.querySelectorAll(".btn-details").forEach((btn) => {
        btn.addEventListener("click", () => {
          const item = state.historyCache.find((x) => String(x.id) === btn.dataset.id);
          if (item) openDetailsModal(item);
        });
      });

      listEl.querySelectorAll(".btn-del-post").forEach((btn) => {
        btn.addEventListener("click", async () => {
          await api(`/api/history/${btn.dataset.id}`, { method: "DELETE" });
          loadHistory();
        });
      });
    } catch (err) {
      console.error("History load error:", err);
    }
  }

  function openDetailsModal(item) {
    const body = $("modal-body");
    body.innerHTML = `
      <div class="trace-meta-grid">
        <div class="trace-box"><small>Language &amp; Script</small><strong>${escapeHtml(item.language)} · ${escapeHtml(item.primary_script)}</strong></div>
        <div class="trace-box"><small>Latency</small><strong>${item.latency_ms} ms</strong></div>
      </div>
      <div class="trace-text-box"><small>Original Text</small>${escapeHtml(item.original_text)}</div>
      <div class="trace-text-box translit"><small>Transliterated Text</small>${escapeHtml(item.transliterated_text)}</div>
      <div class="history-badges" style="margin:10px 0;">
        ${sentimentBadge(item.sentiment_label, item.sentiment_confidence)}
        ${offensiveBadge(item.offensive_label)}
        ${emotionBadge(item.emotion_label, item.emotion_confidence)}
      </div>
      <h4 style="margin:12px 0 6px 0;font-size:0.86rem;">Subword Token Attention Heatmap</h4>
      <div id="modal-attn" class="attention-strip"></div>
    `;
    renderAttentionChips($("modal-attn"), item.tokens, item.attention_weights);
    $("details-modal").classList.remove("hidden");
  }

  // ==================== X STREAM MONITOR ====================
  function stopStreamTimers() {
    if (state.streamPollTimer) {
      clearInterval(state.streamPollTimer);
      state.streamPollTimer = null;
    }
    if (state.countdownTimer) {
      clearInterval(state.countdownTimer);
      state.countdownTimer = null;
    }
  }

  async function loadStreamMonitor() {
    try {
      const lang = $("stream-lang-select").value;
      const [status, ana] = await Promise.all([
        api("/api/stream/status"),
        api(`/api/analytics?language=${encodeURIComponent(lang)}&limit=100`),
      ]);
      state.streamRunning = Boolean(status.running);
      updateStreamButtonUI(status);

      const streamPosts = (ana.recent_posts || []).filter((p) =>
        String(p.source || "").includes("stream")
      );
      $("stream-count").textContent = streamPosts.length;
      const feedEl = $("stream-feed-list");
      feedEl.innerHTML = streamPosts.length
        ? streamPosts
            .slice(0, 25)
            .map(
              (p) => `
              <div class="stream-post-card">
                <div class="history-meta">
                  <span class="badge-pill badge-indigo">${escapeHtml(p.language)}</span>
                  <span>${escapeHtml((p.created_at || "").slice(11, 19))} UTC</span>
                  <span>• ${p.latency_ms} ms</span>
                </div>
                <div style="font-size:0.85rem;font-weight:600;margin-bottom:6px;">${escapeHtml(p.original_text)}</div>
                <div class="history-badges">
                  ${sentimentBadge(p.sentiment_label, p.sentiment_confidence)}
                  ${offensiveBadge(p.offensive_label)}
                  ${emotionBadge(p.emotion_label, p.emotion_confidence)}
                </div>
              </div>`
            )
            .join("")
        : `<div class="empty-box"><div style="font-size:1.5rem;">📡</div><p class="card-hint">Click <strong>"Start Stream Monitor"</strong> or <strong>"Stream 6 Posts"</strong> to classify incoming Dravidian posts in real time.</p></div>`;

      // Live Emotion Distribution bars
      const emoEntries = Object.entries(ana.emotion_distribution || {});
      const maxEmo = Math.max(1, ...emoEntries.map(([, v]) => v));
      $("stream-emotion-bars").innerHTML = emoEntries
        .map(([lbl, val]) => {
          const pct = (val / maxEmo) * 100;
          const color = COLORS[lbl] || "#5b4df6";
          return `
            <div>
              <div class="prob-row-top"><span>${lbl}</span><b>${val}</b></div>
              <div class="prob-track"><div class="prob-fill" style="width:${pct}%;background:${color};"></div></div>
            </div>`;
        })
        .join("");
    } catch (err) {
      console.error("Stream monitor error:", err);
    }
  }

  function updateStreamButtonUI(status) {
    const btn = $("btn-stream-toggle");
    const badge = $("stream-mode-badge");
    if (status.running) {
      btn.textContent = "⏹ Stop Stream Monitor";
      btn.className = "btn-danger-soft";
      badge.textContent = `Live • ${status.mode}`;
      if (!state.streamPollTimer) {
        state.streamPollTimer = setInterval(loadStreamMonitor, 2500);
      }
      if (!state.countdownTimer) {
        state.countdownSec = 30;
        state.countdownTimer = setInterval(() => {
          state.countdownSec -= 1;
          if (state.countdownSec <= 0) {
            state.countdownSec = 30;
            loadStreamMonitor();
          }
          $("stream-countdown").textContent = state.countdownSec;
        }, 1000);
      }
    } else {
      btn.textContent = "▶ Start Stream Monitor";
      btn.className = "btn-emerald";
      badge.textContent = "Idle";
      stopStreamTimers();
    }
  }

  // ==================== MODEL BENCHMARKS ====================
  async function loadBenchmarks() {
    try {
      const [bench, corp, health] = await Promise.all([
        api("/api/benchmarks"),
        api("/api/corpus/stats"),
        api("/health"),
      ]);
      const runs = bench.runs || [];
      const tbody = $("bench-table-body");
      tbody.innerHTML = runs
        .map(
          (r) => `
          <tr>
            <td><strong>${escapeHtml(r.run_name)}</strong></td>
            <td><span class="badge-pill badge-slate">${escapeHtml(r.study_type)}</span></td>
            <td>${escapeHtml(r.backbone)}</td>
            <td>${escapeHtml(r.task_mode)}</td>
            <td>${escapeHtml(r.language_scope)}</td>
            <td><b>${r.sentiment_macro_f1.toFixed(4)}</b></td>
            <td><b>${r.offensive_macro_f1.toFixed(4)}</b></td>
            <td><b>${r.emotion_macro_f1.toFixed(4)}</b></td>
            <td><span class="badge-pill badge-indigo">${r.overall_macro_f1.toFixed(4)}</span></td>
          </tr>`
        )
        .join("");

      const mainRuns = runs.filter((r) => r.language_scope === "All Dravidian");
      renderBenchmarkBars($("bench-chart-wrap"), mainRuns);

      const primary = runs.find((r) => r.run_name.includes("MuRIL + GradNorm")) || runs[0];
      $("nfr-scorecard").innerHTML = `
        <div class="nfr-tile"><small>Sentiment Macro-F1 (&gt; 0.65)</small><strong style="color:#059669;">${primary ? primary.sentiment_macro_f1.toFixed(4) : "—"}</strong></div>
        <div class="nfr-tile"><small>Emotion Macro-F1 (&gt; 0.55)</small><strong style="color:#059669;">${primary ? primary.emotion_macro_f1.toFixed(4) : "—"}</strong></div>
        <div class="nfr-tile"><small>Corpus Capacity</small><strong>${corp.total_examples} / ${corp.max_capacity.toLocaleString()}</strong></div>
        <div class="nfr-tile"><small>Active Backbone</small><strong style="font-size:0.88rem;">${escapeHtml(health.backbone)}</strong></div>
      `;
    } catch (err) {
      console.error("Benchmarks error:", err);
    }
  }

  function renderBenchmarkBars(container, runs) {
    if (!runs.length) {
      container.innerHTML = `<div class="helper-note">Click "Re-run Benchmark Suite" to evaluate all models.</div>`;
      return;
    }
    const w = 520;
    const h = 230;
    const padL = 36;
    const padB = 44;
    const padT = 18;
    const plotH = h - padT - padB;
    const groupW = (w - padL - 10) / runs.length;

    const bars = runs
      .map((r, i) => {
        const gx = padL + i * groupW;
        const bw = Math.min(18, groupW / 4);
        const vals = [
          { v: r.sentiment_macro_f1, c: "#10b981", lbl: "Sent" },
          { v: r.offensive_macro_f1, c: "#3b82f6", lbl: "Off" },
          { v: r.emotion_macro_f1, c: "#f59e0b", lbl: "Emo" },
        ];
        const rects = vals
          .map((item, k) => {
            const bh = item.v * plotH;
            const bx = gx + 10 + k * (bw + 4);
            const by = padT + plotH - bh;
            return `<rect x="${bx}" y="${by}" width="${bw}" height="${bh}" rx="3" fill="${item.c}"><title>${r.run_name} ${item.lbl}: ${item.v}</title></rect>`;
          })
          .join("");
        const shortName = r.run_name.replace("VaakSetu ", "").slice(0, 18);
        return `${rects}<text x="${gx + groupW / 2}" y="${h - 14}" text-anchor="middle" font-size="9" fill="#475569">${escapeHtml(shortName)}</text>`;
      })
      .join("");

    container.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" width="100%" height="230">
        <line x1="${padL}" y1="${padT + plotH}" x2="${w}" y2="${padT + plotH}" stroke="#cbd5e1" />
        <line x1="${padL}" y1="${padT + plotH * 0.35}" x2="${w}" y2="${padT + plotH * 0.35}" stroke="#10b981" stroke-dasharray="4 3" />
        <text x="4" y="${padT + plotH * 0.35 + 3}" font-size="9" fill="#059669">0.65</text>
        ${bars}
      </svg>`;
  }

  // ==================== WIRE UP EVENT LISTENERS ====================
  function initEvents() {
    $("auth-tab-login").addEventListener("click", () => switchAuthMode("login"));
    $("auth-tab-register").addEventListener("click", () => switchAuthMode("register"));

    document.querySelectorAll(".toggle-pw").forEach((btn) => {
      btn.addEventListener("click", () => {
        const inp = $(btn.dataset.target);
        inp.type = inp.type === "password" ? "text" : "password";
      });
    });

    $("login-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      clearAuthAlert();
      try {
        const res = await api("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            email: $("login-email").value.trim(),
            password: $("login-password").value,
          }),
        });
        setSignedInUser(res.user);
      } catch (err) {
        showAuthAlert(err.message, "error");
      }
    });

    $("register-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      clearAuthAlert();
      const pw = $("reg-password").value;
      const cf = $("reg-confirm").value;
      if (pw !== cf) {
        showAuthAlert("Passwords do not match.", "error");
        return;
      }
      try {
        const res = await api("/api/auth/register", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            full_name: $("reg-name").value.trim(),
            email: $("reg-email").value.trim(),
            preferred_language: $("reg-lang").value,
            role: $("reg-role").value,
            password: pw,
          }),
        });
        setSignedInUser(res.user);
      } catch (err) {
        showAuthAlert(err.message, "error");
      }
    });

    $("btn-logout").addEventListener("click", async () => {
      await api("/api/auth/logout", { method: "POST" }).catch(() => {});
      setSignedInUser(null);
    });

    $("btn-edit-name").addEventListener("click", async () => {
      const next = prompt("Update display name:", state.user?.full_name || "");
      if (!next || !next.trim()) return;
      const res = await api("/api/auth/profile", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ full_name: next.trim() }),
      });
      if (res.user) {
        state.user = res.user;
        $("nav-user-name").textContent = res.user.full_name;
        $("hero-user-name").textContent = res.user.full_name;
        $("nav-avatar").textContent = res.user.full_name.charAt(0).toUpperCase();
      }
    });

    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    $("btn-launch-studio").addEventListener("click", () => switchTab("studio"));
    $("btn-view-all-history").addEventListener("click", () => switchTab("history"));

    document.querySelectorAll(".sample-item").forEach((item) => {
      item.addEventListener("click", () => {
        switchTab("studio");
        setStudioMode("text");
        $("studio-lang-select").value = item.dataset.lang;
        $("studio-textarea").value = item.dataset.text;
        runStudioAnalysis();
      });
    });

    document.querySelectorAll(".mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => setStudioMode(btn.dataset.mode));
    });

    $("audio-file-input").addEventListener("change", (e) => {
      const f = e.target.files[0];
      if (!f) return;
      $("audio-file-info").textContent = `Loaded audio: ${f.name} (${(f.size / 1024).toFixed(1)} KB). Enter/verify transcript below and analyze.`;
      if (!$("studio-textarea").value.trim()) {
        $("studio-textarea").value = "Ee cinema chala bagundi bro, music super ga undi!";
      }
    });

    $("btn-csv-upload").addEventListener("click", async () => {
      const file = $("csv-file-input").files[0];
      if (!file) {
        alert("Select a CSV, JSON, or JSONL file first.");
        return;
      }
      const fd = new FormData();
      fd.append("file", file);
      fd.append("dataset_name", $("csv-dataset-name").value || "CustomUpload");
      const res = await api("/api/corpus/upload", { method: "POST", body: fd });
      $("csv-upload-status").textContent = `Parsed ${res.parsed} rows and inserted ${res.inserted} examples (total corpus: ${res.summary.total_examples}).`;
    });

    $("btn-analyze-studio").addEventListener("click", runStudioAnalysis);
    $("btn-export-report").addEventListener("click", () => window.print());

    $("ana-lang-filter").addEventListener("change", loadAnalytics);
    $("ana-scope-filter").addEventListener("change", loadAnalytics);
    $("ana-time-filter").addEventListener("change", loadAnalytics);

    $("history-search").addEventListener("input", loadHistory);
    $("history-lang-filter").addEventListener("change", loadHistory);
    $("btn-clear-history").addEventListener("click", async () => {
      if (!confirm("Clear all your private analysis history?")) return;
      await api("/api/history", { method: "DELETE" });
      loadHistory();
    });

    $("btn-close-modal").addEventListener("click", () => $("details-modal").classList.add("hidden"));
    document.querySelector(".modal-backdrop").addEventListener("click", () => $("details-modal").classList.add("hidden"));

    // Stream monitor
    $("btn-stream-toggle").addEventListener("click", async () => {
      if (state.streamRunning) {
        const s = await api("/api/stream/stop", { method: "POST" });
        state.streamRunning = false;
        updateStreamButtonUI(s);
      } else {
        const lang = $("stream-lang-select").value;
        const hash = $("stream-hashtag-select").value;
        const token = $("stream-bearer-input").value.trim();
        const s = await api("/api/stream/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            languages: lang === "All" ? null : [lang],
            keywords: hash ? [hash] : null,
            bearer_token: token || null,
            tweets_per_minute: 75,
          }),
        });
        state.streamRunning = true;
        updateStreamButtonUI(s);
        loadStreamMonitor();
      }
    });

    $("btn-stream-burst").addEventListener("click", async () => {
      const lang = $("stream-lang-select").value;
      const hash = $("stream-hashtag-select").value;
      await api("/api/stream/tick", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          count: 6,
          languages: lang === "All" ? null : [lang],
          keywords: hash ? [hash] : null,
        }),
      });
      loadStreamMonitor();
    });

    $("btn-stream-refresh").addEventListener("click", loadStreamMonitor);
    $("stream-lang-select").addEventListener("change", loadStreamMonitor);

    // Benchmarks & Lab
    $("btn-rerun-benchmarks").addEventListener("click", async () => {
      const btn = $("btn-rerun-benchmarks");
      btn.disabled = true;
      btn.textContent = "⏳ Running Suite...";
      try {
        await api("/api/benchmarks/run", { method: "POST" });
        await loadBenchmarks();
      } finally {
        btn.disabled = false;
        btn.textContent = "🔁 Re-run Benchmark Suite";
      }
    });

    $("btn-run-augment").addEventListener("click", async () => {
      const res = await api("/api/augment", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ languages: ["Kannada", "Malayalam"], multiplier: 2 }),
      });
      $("aug-status").textContent = `Generated ${res.generated} synthetic training rows (${res.inserted} newly inserted; excluded from eval).`;
      loadBenchmarks();
    });

    $("btn-run-xl").addEventListener("click", async () => {
      const btn = $("btn-run-xl");
      btn.disabled = true;
      btn.textContent = "⏳ Evaluating...";
      try {
        const res = await api("/api/cross-lingual", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ target_language: $("xl-target-lang").value }),
        });
        $("xl-results").innerHTML = `
          <div class="nfr-grid" style="margin-top:8px;">
            <div class="nfr-tile"><small>Zero-Shot (${res.target_language})</small><strong>Sent: ${res.zero_shot.sentiment_macro_f1} · Emo: ${res.zero_shot.emotion_macro_f1}</strong></div>
            <div class="nfr-tile"><small>${res.few_shot_examples_used}-Shot Fine-Tuned</small><strong>Sent: ${res.few_shot_32.sentiment_macro_f1} · Emo: ${res.few_shot_32.emotion_macro_f1}</strong></div>
          </div>`;
      } finally {
        btn.disabled = false;
        btn.textContent = "🔀 Run Zero-Shot vs 32-Shot";
      }
    });

    ["alpha", "beta", "gamma"].forEach((k) => {
      $(`in-${k}`).addEventListener("input", (e) => {
        $(`val-${k}`).textContent = e.target.value;
      });
    });

    $("btn-train-mtl").addEventListener("click", async () => {
      const btn = $("btn-train-mtl");
      btn.disabled = true;
      $("train-status").textContent = "Training PyTorch MTL model...";
      try {
        const res = await api("/api/train", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            alpha: parseFloat($("in-alpha").value),
            beta: parseFloat($("in-beta").value),
            gamma: parseFloat($("in-gamma").value),
            use_gradnorm: $("in-gradnorm").checked,
            epochs: 14,
          }),
        });
        $("train-status").textContent = `Trained! Test Macro-F1 → Sentiment: ${res.metrics.sentiment_macro_f1}, Offensive: ${res.metrics.offensive_macro_f1}, Emotion: ${res.metrics.emotion_macro_f1}`;
      } finally {
        btn.disabled = false;
      }
    });

    setupSpeechCapture();
  }

  document.addEventListener("DOMContentLoaded", () => {
    initEvents();
    bootstrapAuth();
  });
})();
