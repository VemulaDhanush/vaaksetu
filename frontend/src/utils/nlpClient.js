const API_BASE = import.meta.env?.VITE_API_URL || "http://127.0.0.1:8000";

export const LANGUAGE_LABELS = {
  te: "Telugu (తెలుగు)",
  ta: "Tamil (தமிழ்)",
  kn: "Kannada (ಕನ್ನಡ)",
  ml: "Malayalam (മലയാളം)",
  hi: "Hindi (हिन्दी)",
};

export const EMOTION_EMOJIS = {
  Joy: "😊",
  Anger: "😠",
  Sadness: "😢",
  Fear: "😨",
  Surprise: "😲",
  Disgust: "🤢",
};

export const SENTIMENT_EMOJIS = {
  Positive: "😄",
  Negative: "😞",
  Neutral: "😐",
  "Mixed-Feelings": "🤔",
  "Mixed Feelings": "🤔",
};

export const OFFENSIVE_EMOJIS = {
  Offensive: "⚠️",
  "Not Offensive": "✅",
};

export const DRAVIDIAN_SAMPLES = [
  {
    lang: "te",
    label: "Telugu",
    tag: "#TeluguCinema",
    color: "indigo",
    text: "Ee movie interval bang chala bagundi bro, kaani second half koncham slow ga undi.",
  },
  {
    lang: "ta",
    label: "Tamil",
    tag: "#Kollywood",
    color: "cyan",
    text: "Semma BGM da! Theatre la fans ellorum celebrate panranga, goosebumps guaranteed!",
  },
  {
    lang: "kn",
    label: "Kannada",
    tag: "#Sandalwood",
    color: "amber",
    text: "Traffic problem tumba worst agide guru, daily office ge hogodu kashta agide.",
  },
  {
    lang: "ml",
    label: "Malayalam",
    tag: "#Mollywood",
    color: "pink",
    text: "Climax twist kandittu njan shock aayi poyi! Adipoli direction and acting.",
  },
  {
    lang: "hi",
    label: "Hindi",
    tag: "#Bollywood",
    color: "emerald",
    text: "Yeh movie bahut accha tha bhai, music aur climax ekdam mast lagaa!",
  },
];

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || data.error || `Request failed (${res.status})`);
  }
  return data;
}

// Local offline fallback when FastAPI server isn't reachable
const LOCAL_USERS_KEY = "vaaksetu_local_users";
const LOCAL_RECORDS_KEY = "vaaksetu_local_records";

export async function registerUser({ full_name, email, password }) {
  try {
    return await request("/api/register", {
      method: "POST",
      body: JSON.stringify({ full_name, email, password }),
    });
  } catch (err) {
    if (!String(err.message).includes("Failed to fetch")) throw err;
    const users = JSON.parse(localStorage.getItem(LOCAL_USERS_KEY) || "[]");
    const cleanEmail = email.trim().toLowerCase();
    if (users.some((u) => u.email === cleanEmail)) {
      throw new Error("An account with this email already exists.");
    }
    const newUser = { id: Date.now(), name: full_name.trim(), email: cleanEmail, password };
    users.push(newUser);
    localStorage.setItem(LOCAL_USERS_KEY, JSON.stringify(users));
    return { user: { id: newUser.id, name: newUser.name, email: newUser.email }, offline: true };
  }
}

export async function loginUser({ email, password }) {
  try {
    return await request("/api/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    });
  } catch (err) {
    if (!String(err.message).includes("Failed to fetch")) throw err;
    const users = JSON.parse(localStorage.getItem(LOCAL_USERS_KEY) || "[]");
    const found = users.find(
      (u) => u.email === email.trim().toLowerCase() && u.password === password
    );
    if (!found) throw new Error("Backend offline and no local matching account found.");
    return { user: { id: found.id, name: found.name, email: found.email }, offline: true };
  }
}

export async function updateUserName({ email, full_name }) {
  try {
    return await request("/api/user/name", {
      method: "PATCH",
      body: JSON.stringify({ email, full_name }),
    });
  } catch (err) {
    if (!String(err.message).includes("Failed to fetch")) throw err;
    return { user: { email, name: full_name.trim() }, offline: true };
  }
}

export async function analyzePost({ user_email, text, source_type = "text", language_hint = "auto", backbone = "muril", save = true }) {
  try {
    return await request("/api/analyze", {
      method: "POST",
      body: JSON.stringify({ user_email, text, source_type, language_hint, backbone, save }),
    });
  } catch (err) {
    if (!String(err.message).includes("Failed to fetch")) throw err;
    const fallback = simulateLocalFallback(user_email, text, source_type, language_hint, backbone);
    if (save) {
      const existing = JSON.parse(localStorage.getItem(LOCAL_RECORDS_KEY) || "[]");
      existing.unshift(fallback);
      localStorage.setItem(LOCAL_RECORDS_KEY, JSON.stringify(existing.slice(0, 300)));
    }
    return fallback;
  }
}

export async function fetchUserAnalyses(email) {
  try {
    const data = await request(`/api/analyses/${encodeURIComponent(email)}`);
    return data.records || [];
  } catch (_) {
    const all = JSON.parse(localStorage.getItem(LOCAL_RECORDS_KEY) || "[]");
    return all.filter((r) => r.user_email === email.trim().toLowerCase());
  }
}

export async function deleteAnalysisById(recordId) {
  try {
    return await request(`/api/analyses/${recordId}`, { method: "DELETE" });
  } catch (_) {
    const all = JSON.parse(localStorage.getItem(LOCAL_RECORDS_KEY) || "[]");
    localStorage.setItem(
      LOCAL_RECORDS_KEY,
      JSON.stringify(all.filter((r) => r.id !== recordId))
    );
    return { deleted: true };
  }
}

export async function clearUserAnalyses(email) {
  try {
    return await request(`/api/analyses/clear/${encodeURIComponent(email)}`, { method: "DELETE" });
  } catch (_) {
    const all = JSON.parse(localStorage.getItem(LOCAL_RECORDS_KEY) || "[]");
    localStorage.setItem(
      LOCAL_RECORDS_KEY,
      JSON.stringify(all.filter((r) => r.user_email !== email.trim().toLowerCase()))
    );
    return { cleared: 1 };
  }
}

export async function fetchBenchmarks() {
  try {
    const data = await request("/api/benchmarks");
    return data.runs || [];
  } catch (_) {
    return [];
  }
}

export async function rerunBenchmarks() {
  return await request("/api/benchmarks/run", { method: "POST" });
}

export async function transcribeUploadedAudio({ filename, wav_base64, language_hint = "auto" }) {
  return await request("/api/audio/transcribe", {
    method: "POST",
    body: JSON.stringify({ filename, wav_base64, language_hint }),
  });
}

export async function extractDocumentText({ filename, content_base64 }) {
  return await request("/api/document/extract", {
    method: "POST",
    body: JSON.stringify({ filename, content_base64 }),
  });
}

export async function extractImageOcr({ filename, image_base64, language_hint = "auto" }) {
  return await request("/api/image/ocr", {
    method: "POST",
    body: JSON.stringify({ filename, image_base64, language_hint }),
  });
}

export async function runBackTranslation(languages = ["Kannada", "Malayalam"], multiplier = 2) {
  return await request("/api/augment", {
    method: "POST",
    body: JSON.stringify({ languages, multiplier }),
  });
}

export async function runCrossLingualTransfer(target_language = "Kannada") {
  return await request("/api/cross-lingual", {
    method: "POST",
    body: JSON.stringify({ target_language }),
  });
}

export async function trainMtlModel({ alpha = 1.0, beta = 0.9, gamma = 1.1, use_gradnorm = true, epochs = 12 }) {
  return await request("/api/train", {
    method: "POST",
    body: JSON.stringify({ alpha, beta, gamma, use_gradnorm, epochs }),
  });
}

export async function fetchStreamSamples() {
  try {
    const data = await request("/api/stream/samples");
    return data.samples || [];
  } catch (_) {
    return DRAVIDIAN_SAMPLES.map((s) => ({ language: s.label, text: s.text }));
  }
}

export function normalizePercentages(probsObj) {
  const entries = Object.entries(probsObj || {});
  if (!entries.length) return {};
  const totalRaw = entries.reduce((sum, [, v]) => sum + Math.max(0, Number(v) || 0), 0) || 1;
  const tenths = {};
  let maxKey = entries[0][0];
  let maxVal = -1;
  let sumTenths = 0;

  entries.forEach(([k, v]) => {
    const val = Math.max(0, Number(v) || 0);
    if (val > maxVal) {
      maxVal = val;
      maxKey = k;
    }
    const t = Math.round((val / totalRaw) * 1000);
    tenths[k] = t;
    sumTenths += t;
  });

  tenths[maxKey] = Math.max(0, (tenths[maxKey] || 0) + (1000 - sumTenths));
  const out = {};
  entries.forEach(([k]) => {
    out[k] = (tenths[k] / 10).toFixed(1);
  });
  return out;
}

export function simulateLocalFallback(user_email, text, source_type, language_hint, backbone) {
  const lower = text.toLowerCase();
  const words = lower.match(/[\w\u0900-\u0D7F]+/g) || [];
  const countMatches = (cues) => words.filter((w) => cues.includes(w)).length;

  const posCues = [
    "good", "great", "awesome", "amazing", "super", "superb", "best", "love", "loved",
    "accha", "acha", "achha", "badiya", "badhiya", "mast", "zabardast", "shandar", "khush", "khushi", "pyaar",
    "अच्छा", "बढ़िया", "मस्त", "जबरदस्त", "शानदार", "खुश", "खुशी", "प्यार",
    "happy", "fresh", "bright", "holiday", "holidays", "passed", "bagundi", "bagunnava", "bagunava", "manchi", "keka",
    "semma", "nalla", "adipoli", "pwoli", "chennagide", "sakkath", "istam", "ishtam",
    "nachindi", "santhosham", "anandam", "khushi", "బాగుంది", "ఇష్టం", "బర్త్", "హ్యాపీ", "హాలిడేస్", "సంతోషం", "ఆనందం",
    "రామ", "రామా", "రామయ్య", "సీతారామయ్య", "కోదండరామయ్య", "అయోధ్య", "భద్రాచల", "మహావిష్ణు", "కృష్ణ", "అయ్యప్ప", "స్వామి", "గణపతి", "వినాయక", "శివ", "హనుమాన్", "గోవింద", "బాలాజీ", "సాయిబాబా", "ప్రభువయ్యా",
    "rama", "ramayya", "krishna", "ayyappa", "ganapathi", "vinayaka", "shiva", "hanuman", "govinda", "balaji", "saibaba",
  ];
  const angerCues = [
    "angry", "anger", "irritating", "annoying", "kopam", "kaduppu", "kopa", "deshyam",
    "frustrated", "headache", "hate", "stupid", "idiot", "nonsense", "fraud", "scam", "fake",
    "siggu", "toxic", "kevalam", "vrithiketta", "falthu", "faltu", "kathalu", "natakalu",
    "sollu", "lawde", "lawda", "laude", "chutiya", "edava", "yedava", "yedhava", "vedhava", "howla",
    "కోపం", "చిరాకు", "ఓవరాక్షన్", "పగలగొడతా", "పగలకొడతా", "యెదవ", "ఎదవ", "వెధవ", "పిచ్చోడా",
  ];
  const sadCues = [
    "sad", "baadha", "baadhaga", "badha", "sogam", "bejar", "sankadam", "disappointed",
    "cry", "miss", "pain", "sorry", "kashta", "slow", "boring", "nachatle", "nachaledu",
    "vellaltledhu", "vellatledu", "bagoledu", "baledhu", "fail", "failed", "బాధ", "బాధగా", "సాడ్", "దుఃఖం",
  ];
  const fearCues = [
    "fear", "bhayam", "bayam", "bhaya", "pedi", "scary", "scared", "horror", "ghost", "terrified", "భయం",
  ];
  const disgustCues = [
    "disgust", "disgusting", "asahyam", "daridram", "daridra", "chetha", "chetta",
    "mokkai", "mokka", "kuppa", "trash", "garbage", "waste", "mosham", "mosam", "ketta", "అసహ్యం", "చెత్త",
  ];
  const surpCues = [
    "surprise", "surprised", "shock", "shocked", "wow", "omg", "twist",
    "unexpected", "abbo", "avuna", "nijama", "ఆశ్చర్యం", "షాక్",
  ];
  const offCues = [
    "stupid", "idiot", "moron", "dumb", "dumbass", "jerk", "clown", "creep", "bastard", "bitch",
    "fuck", "fucking", "shit", "bullshit", "asshole", "dick", "cunt", "whore", "slut", "scumbag",
    "retard", "stfu", "wtf", "rascal", "shameless", "loser", "scammer", "worthless", "brainless",
    "vedhava", "edava", "yedava", "yedhava", "chetta", "chetha", "muttal", "kevalam", "loosu",
    "daridra", "daridram", "patti", "mandan", "pottan", "thendi", "kazhuveri", "vrithiketta",
    "falthu", "faltu", "howla", "howle", "lucha", "chillar", "jhatu", "tatti", "chapri",
    "lawde", "laude", "lawda", "lauda", "chutiya", "chutiye", "madarchod", "bhenchod", "harami",
    "kamina", "saala", "randi", "kutta", "suar", "bewakoof", "ghatiya", "nalayak", "bc", "mc", "bsdk",
    "lanja", "lanjakodaka", "donga", "siggu", "sigguledu", "fraud", "scam", "trash", "nonsense",
    "toxic", "arive", "arivu", "buddi", "buddhi", "natakalu", "sollu", "bonda",
    "kodaka", "dengey", "pooka", "modda", "erripuka", "kojja", "munda", "neechuda", "sannasi",
    "daddamma", "thingari", "jaffa", "overaction", "pagal", "poramboku", "porambokku", "poruki",
    "thevidiya", "punda", "thaayoli", "naaye", "saniyan", "bewarsi", "soole", "nanmaga", "huccha",
    "dadda", "moorkha", "myre", "kunna", "poori", "chavata", "dikkumalina", "durmarguda",
    "ఓవరాక్షన్", "పగలగొడతా", "పగలకొడతా", "కొడతా", "తంతాను", "చంపుతా", "నరుకుతా",
    "యెదవ", "ఎదవ", "వెధవ", "పిచ్చోడా", "సన్నాసి", "దద్దమ్మ", "బేవకూఫ్", "పాగల్",
    "లంజ", "దెంగేయ్", "మొడ్డ", "పూక", "కొడకా", "దొంగ", "సిగ్గు", "సిగ్గుమాలిన", "నీచుడా",
    "పీకుతావా", "సైతానే", "కొడుతారో", "తోలురో", "పెగుల్", "బొంద", "సావు", "మొల్దారం", "సేవాలే",
    "லூசு", "நாயே", "முட்டாள்", "தேவடியா", "புண்டை", "தாயோளி", "பொறம்போக்கு",
    "ಬೇವರ್ಸಿ", "ಸೂಳೆ", "ಮೂರ್ಖ", "ದ್ರೋಹಿ", "ಹುಚ್ಚ",
    "പട്ടി", "തെണ്ടി", "മണ്ടൻ", "മൈരേ", "കുണ്ണ", "പൂറി", "കഴുവേറി",
  ];

  const hasNotBad = /\b(not bad|no problem|no worries)\b/.test(lower);
  const hasNegatedPos = /\b(bagundi|manchi|nalla|chennagide|kollam|good|happy|istam|ishtam)\s+(ledu|ledhu|illa|illai|alla)\b|\b(not good|not happy|dont like|don't like|bagoledu|baledhu|nachatle|nachaledu|chennagilla|kollilla|pidikala)\b/.test(lower);
  const hasTargetedOff = /\b(siggu ledu|arive illa|arivu illa|buddi ledu|buddhi ledu|waste fellows?|fake fellows?|worst fellows?|rey waste|nuvu waste|nuvvu waste|nee ayya|cheppu thegud+hi|cheppu tegud+i|cheppu thegut+undi|cheppu tho|kathalu padaku|kathalu padut+hunava|kathalu cheppaku)\b/.test(lower) || /(నీ అక్క|నీ అయ్య|నీ అమ్మ|చెప్పు తెగు|చెప్పుతో|కథలు పడకు|కథలు పడుతున్నా|కథలు చెప్పకు|రేయ్\s+\S*\s*వేస్ట్|అది\s+\S*\s*వేస్ట్|వేస్ట్\s+(గా|గాడు|దానా|ఫెలో))/.test(lower);

  const posHits = countMatches(posCues) + (hasNotBad ? 1 : 0);
  const angerHits = countMatches(angerCues) + (hasTargetedOff ? 1 : 0);
  const sadHits = countMatches(sadCues) + (hasNegatedPos ? 1 : 0);
  const fearHits = countMatches(fearCues);
  const disgustHits = countMatches(disgustCues);
  const surpHits = countMatches(surpCues);
  const offHits = countMatches(offCues) + (hasTargetedOff ? 1 : 0);

  const isOff = offHits > 0;
  const effectivePos = hasNegatedPos ? Math.max(0, posHits - 1) : posHits;
  const negHits = angerHits + sadHits + fearHits + disgustHits + (hasNegatedPos ? 1 : 0);

  const sentLabel =
    effectivePos > 0 && negHits > 0
      ? "Mixed-Feelings"
      : effectivePos > negHits
      ? "Positive"
      : negHits > effectivePos
      ? "Negative"
      : "Neutral";

  let emoLabel = "Joy";
  let emotionProbs = { Joy: 0.55, Anger: 0.08, Sadness: 0.14, Fear: 0.06, Surprise: 0.11, Disgust: 0.06 };
  if (angerHits > 0 || offHits > 0) {
    emoLabel = "Anger";
    emotionProbs = { Joy: 0.04, Anger: 0.62, Sadness: 0.06, Fear: 0.04, Surprise: 0.04, Disgust: 0.20 };
  } else if (fearHits > 0) {
    emoLabel = "Fear";
    emotionProbs = { Joy: 0.04, Anger: 0.06, Sadness: 0.08, Fear: 0.72, Surprise: 0.06, Disgust: 0.04 };
  } else if (disgustHits > 0) {
    emoLabel = "Disgust";
    emotionProbs = { Joy: 0.04, Anger: 0.22, Sadness: 0.07, Fear: 0.04, Surprise: 0.04, Disgust: 0.59 };
  } else if (sadHits > 0) {
    emoLabel = "Sadness";
    emotionProbs = { Joy: 0.04, Anger: 0.07, Sadness: 0.72, Fear: 0.07, Surprise: 0.05, Disgust: 0.05 };
  } else if (surpHits > 0) {
    emoLabel = "Surprise";
    emotionProbs = { Joy: 0.14, Anger: 0.07, Sadness: 0.08, Fear: 0.09, Surprise: 0.54, Disgust: 0.08 };
  } else if (effectivePos > negHits) {
    emoLabel = "Joy";
    emotionProbs = { Joy: 0.74, Anger: 0.04, Sadness: 0.05, Fear: 0.04, Surprise: 0.09, Disgust: 0.04 };
  } else if (negHits > effectivePos) {
    emoLabel = "Anger";
    emotionProbs = { Joy: 0.04, Anger: 0.42, Sadness: 0.28, Fear: 0.05, Surprise: 0.04, Disgust: 0.17 };
  }

  const tokens = ["[CLS]", ...text.split(/\s+/).slice(0, 20), "[SEP]"];
  const attentions = tokens.map((t, i) => ({
    token: t,
    weight: i === 0 || i === tokens.length - 1 ? 0.1 : Number((0.45 + ((i * 19) % 45) / 100).toFixed(2)),
  }));
  return {
    id: Date.now(),
    user_email: user_email.toLowerCase(),
    source_type,
    original_text: text,
    normalized_text: text,
    detected_language: language_hint === "auto" ? (/[\u0900-\u097F]/.test(text) ? "hi" : "te") : language_hint,
    detected_script: /[\u0900-\u0D7F]/.test(text) ? (/[a-zA-Z]/.test(text) ? "code_mixed" : "native") : "romanized",
    backbone,
    sentiment_label: sentLabel,
    sentiment_conf: 0.85,
    sentiment_probs: {
      Positive: sentLabel === "Positive" ? 0.85 : 0.05,
      Negative: sentLabel === "Negative" ? 0.82 : 0.05,
      Neutral: sentLabel === "Neutral" ? 0.8 : 0.05,
      "Mixed-Feelings": sentLabel === "Mixed-Feelings" ? 0.8 : 0.05,
    },
    offensive_label: isOff ? "Offensive" : "Not Offensive",
    offensive_prob: isOff ? 0.88 : 0.0186,
    emotion_label: emoLabel,
    emotion_conf: emotionProbs[emoLabel],
    emotion_probs: emotionProbs,
    token_attentions: attentions,
    linguistic_note: "Offline fallback estimate (start FastAPI backend on port 8000 for live PyTorch MTL inference).",
    latency_ms: 18.4,
    created_at_ms: Date.now(),
  };
}

export function exportAcademicReport(record) {
  const win = window.open("", "_blank", "width=900,height=720");
  if (!win) return;
  const chips = (record.token_attentions || [])
    .map(
      (t) =>
        `<span style="display:inline-block;padding:4px 8px;margin:3px;border-radius:6px;background:#eef2ff;border:1px solid #c7d2fe;font-family:monospace;font-size:12px;">${t.token} <b>(${t.weight})</b></span>`
    )
    .join("");
  win.document.write(`
    <!doctype html>
    <html><head><title>VAAKSETU Academic Inference Report</title>
    <style>
      body { font-family: Inter, Arial, sans-serif; padding: 32px; color: #0f172a; line-height: 1.5; }
      h1 { margin: 0 0 6px 0; color: #312e81; }
      .meta { color: #475569; font-size: 13px; margin-bottom: 20px; }
      .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 16px 0; }
      .card { border: 1px solid #cbd5e1; border-radius: 10px; padding: 12px; background: #f8fafc; }
      .box { border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px; margin-bottom: 12px; }
    </style></head><body>
      <h1>VAAKSETU — Multi-Task NLP Inference Report</h1>
      <div class="meta">Backbone: ${record.backbone} • Language: ${LANGUAGE_LABELS[record.detected_language] || record.detected_language} • Script: ${record.detected_script} • Latency: ${record.latency_ms} ms</div>
      <div class="box"><strong>Original Text:</strong><br/>${record.original_text}</div>
      <div class="box"><strong>Normalized / Transliterated Text:</strong><br/>${record.normalized_text}</div>
      <div class="grid">
        <div class="card"><strong>Head A: Sentiment</strong><div style="font-size:20px;font-weight:700;color:#059669;">${SENTIMENT_EMOJIS[record.sentiment_label] || ""} ${record.sentiment_label} (${Math.round(record.sentiment_conf * 100)}%)</div></div>
        <div class="card"><strong>Head B: Offensive</strong><div style="font-size:20px;font-weight:700;color:#2563eb;">${OFFENSIVE_EMOJIS[record.offensive_label] || ""} ${record.offensive_label} (p=${record.offensive_prob.toFixed(4)})</div></div>
        <div class="card"><strong>Head C: Emotion</strong><div style="font-size:20px;font-weight:700;color:#d97706;">${EMOTION_EMOJIS[record.emotion_label] || ""} ${record.emotion_label} (${Math.round(record.emotion_conf * 100)}%)</div></div>
      </div>
      <div class="box"><strong>Subword Token Attention Weights (MuRIL WordPiece, Max_Len=128):</strong><br/>${chips}</div>
      <p style="font-size:12px;color:#64748b;">Note: ${record.linguistic_note || ""}</p>
      <script>window.print();</script>
    </body></html>
  `);
  win.document.close();
}
