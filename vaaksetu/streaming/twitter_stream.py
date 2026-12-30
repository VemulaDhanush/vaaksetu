"""Twitter/X v2 Filtered Stream client and Hasoc/DravidianCodeMix fallback stream."""

from __future__ import annotations

import json
import os
import random
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests

from vaaksetu.config import SUPPORTED_LANGUAGES, TWITTER_FILTER_KEYWORDS
from vaaksetu.db import VaakSetuDB, get_db
from vaaksetu.models import VaakSetuPredictor, get_predictor

try:
    import tweepy  # type: ignore

    TWEEPY_AVAILABLE = True
except Exception:
    tweepy = None
    TWEEPY_AVAILABLE = False


# Realistic live Dravidian social media stream feed (Hasoc / Custom Telugu / DravidianCodeMix fallback)
STREAM_REPLAY_POOL: List[Dict[str, str]] = [
    {"language": "Telugu", "text": "ఈరోజు Hyderabad లో weather చాలా బాగుంది, happy morning vibes! #Telugu"},
    {"language": "Telugu", "text": "Ee new Telugu movie trailer chala bagundi bro, full goosebumps! #Tollywood"},
    {"language": "Telugu", "text": "Traffic police fine scam chetta system, kopam vastondi! #Hyderabad"},
    {"language": "Telugu", "text": "First half super kani second half konchem slow ga undi mixed feeling. #Tollywood"},
    {"language": "Telugu", "text": "Heavy rain alert in coastal Andhra, bhayam ga undi please stay safe."},
    {"language": "Telugu", "text": "Metro timings today morning 6:30 ki update ayyayi #Hyderabad"},
    {"language": "Telugu", "text": "Assalu waste fellow la unnadu aa fake account, asahyam vestondi chi!"},
    {"language": "Telugu", "text": "Friend concert miss ayyadu ani chala badha ga undi today."},
    {"language": "Tamil", "text": "Semma song machan! Anirudh BGM vera level joy #Tamil #Kollywood"},
    {"language": "Tamil", "text": "இந்த படம் ரொம்ப நல்லா இருக்கு, theatre full energy! #Tamil"},
    {"language": "Tamil", "text": "Mokka troll account block pannunga, kevalam a pesuranga idiot! #Chennai"},
    {"language": "Tamil", "text": "Cyclone rain alert romba bayam a irukku, Chennai safe ah irunga."},
    {"language": "Tamil", "text": "Visuals semma but climax romba sogam mixed feelings #Kollywood"},
    {"language": "Tamil", "text": "Chennai metro feeder bus route today morning start aaguthu."},
    {"language": "Kannada", "text": "Bengaluru weather tumba chennagide guru, full khushi! #Kannada"},
    {"language": "Kannada", "text": "ಈ ಸಿನಿಮಾ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ, Sakkath music! #Sandalwood"},
    {"language": "Kannada", "text": "Daridra fraud link kalsbeda stupid, tumba kopa bartide! #Bengaluru"},
    {"language": "Kannada", "text": "Songs super adre story konchem slow mixed feeling guru."},
    {"language": "Kannada", "text": "Night rain storm warning keli bhaya agtide safe agiri."},
    {"language": "Malayalam", "text": "Adipoli padam machane! Pwoli theatre experience #Malayalam #Mollywood"},
    {"language": "Malayalam", "text": "ഈ സിനിമ അടിപൊളി ആണ്, super santhosham! #Kochi"},
    {"language": "Malayalam", "text": "Verum trash scam comment idiot, arappu thonni!"},
    {"language": "Malayalam", "text": "Heavy rain flood alert kettittu pedi aavunnu Kochi safe aano?"},
    {"language": "Malayalam", "text": "Acting kollam pakshe climax konjam sankadam mixed feelings."},
]


class LiveStreamManager:
    """Manages Twitter/X v2 Filtered Stream or Hasoc/DravidianCodeMix fallback stream."""

    def __init__(
        self,
        db: Optional[VaakSetuDB] = None,
        predictor: Optional[VaakSetuPredictor] = None,
    ) -> None:
        self.db = db or get_db()
        self.predictor = predictor or get_predictor()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.RLock()
        self._session_id: Optional[int] = None
        self._running = False
        self._mode = "fallback_corpus"
        self._languages: List[str] = list(SUPPORTED_LANGUAGES)
        self._keywords: List[str] = []
        self._processed_count = 0
        self._latencies: List[float] = []
        self._last_error: Optional[str] = None

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            avg_lat = round(sum(self._latencies) / len(self._latencies), 2) if self._latencies else 0.0
            return {
                "running": self._running,
                "mode": self._mode,
                "tweepy_installed": TWEEPY_AVAILABLE,
                "languages": list(self._languages),
                "keywords": list(self._keywords),
                "tweets_processed": self._processed_count,
                "avg_latency_ms": avg_lat,
                "session_id": self._session_id,
                "last_error": self._last_error,
            }

    def ingest_tweet(
        self,
        text: str,
        language: Optional[str] = None,
        external_id: Optional[str] = None,
        source: str = "twitter_stream",
    ) -> Dict[str, Any]:
        """Classify one incoming tweet across all 3 MTL tasks and store it in SQLite."""
        pred = self.predictor.predict(text, language=language)
        pred["external_id"] = external_id or f"tw_{uuid.uuid4().hex[:12]}"
        pred["source"] = source
        pred["created_at"] = datetime.now(timezone.utc).isoformat()
        row_id = self.db.save_analyzed_post(pred)
        pred["id"] = row_id

        with self._lock:
            self._processed_count += 1
            self._latencies.append(float(pred["latency_ms"]))
            if len(self._latencies) > 200:
                self._latencies = self._latencies[-200:]
            if self._session_id is not None:
                avg_lat = sum(self._latencies) / len(self._latencies)
                self.db.create_or_update_stream_session(
                    mode=self._mode,
                    languages=self._languages,
                    keywords=self._keywords,
                    status="running" if self._running else "idle",
                    tweets_processed=self._processed_count,
                    avg_latency_ms=round(avg_lat, 2),
                    session_id=self._session_id,
                )
        return pred

    def ingest_batch(
        self,
        count: int = 8,
        languages: Optional[List[str]] = None,
        keywords: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Synchronously stream & classify a batch of Dravidian tweets (fallback corpus)."""
        active_langs = languages or list(SUPPORTED_LANGUAGES)
        pool = [item for item in STREAM_REPLAY_POOL if item["language"] in active_langs]
        if keywords:
            kw_lower = [k.lower().strip() for k in keywords if k.strip()]
            filtered = [
                item
                for item in pool
                if any(kw in item["text"].lower() for kw in kw_lower)
            ]
            if filtered:
                pool = filtered
        if not pool:
            pool = list(STREAM_REPLAY_POOL)

        rng = random.Random()
        results: List[Dict[str, Any]] = []
        for _ in range(count):
            sample = rng.choice(pool)
            res = self.ingest_tweet(
                text=sample["text"],
                language=sample["language"],
                source="twitter_stream_fallback",
            )
            results.append(res)
        return results

    def _run_twitter_v2_stream(self, bearer_token: str, keywords: List[str]) -> bool:
        """Attempt Twitter/X v2 Filtered Stream connection; return False if unavailable."""
        headers = {"Authorization": f"Bearer {bearer_token}"}
        rule_value = " OR ".join(keywords[:8]) if keywords else "#Telugu OR #Tamil OR #Kannada OR #Malayalam"
        try:
            rules_url = "https://api.twitter.com/2/tweets/search/stream/rules"
            requests.post(
                rules_url,
                headers=headers,
                json={"add": [{"value": rule_value, "tag": "vaaksetu-dravidian"}]},
                timeout=8,
            )
            stream_url = "https://api.twitter.com/2/tweets/search/stream?tweet.fields=lang,created_at"
            with requests.get(stream_url, headers=headers, stream=True, timeout=15) as resp:
                if resp.status_code != 200:
                    self._last_error = f"Twitter API v2 returned HTTP {resp.status_code}; switched to Hasoc/DravidianCodeMix fallback."
                    return False
                for line in resp.iter_lines(decode_unicode=True):
                    if self._stop_event.is_set():
                        return True
                    if not line:
                        continue
                    payload = json.loads(line)
                    data = payload.get("data", {})
                    text = data.get("text", "").strip()
                    if text:
                        self.ingest_tweet(
                            text=text,
                            external_id=data.get("id"),
                            source="twitter_api_v2",
                        )
            return True
        except Exception as exc:
            self._last_error = f"Twitter API v2 unreachable ({exc}); using Hasoc/DravidianCodeMix fallback stream."
            return False

    def _worker(self, bearer_token: Optional[str], interval_sec: float) -> None:
        if bearer_token:
            with self._lock:
                self._mode = "twitter_api_v2"
            ok = self._run_twitter_v2_stream(bearer_token, self._keywords)
            if ok or self._stop_event.is_set():
                with self._lock:
                    self._running = False
                return

        with self._lock:
            self._mode = "hasoc_fallback_stream"

        while not self._stop_event.is_set():
            self.ingest_batch(count=1, languages=self._languages, keywords=self._keywords)
            self._stop_event.wait(interval_sec)

    def start(
        self,
        languages: Optional[List[str]] = None,
        keywords: Optional[List[str]] = None,
        bearer_token: Optional[str] = None,
        tweets_per_minute: int = 60,
    ) -> Dict[str, Any]:
        """Start background real-time stream worker (>50 tweets/min default)."""
        with self._lock:
            if self._running:
                return self.get_status()

            self._languages = languages or list(SUPPORTED_LANGUAGES)
            if keywords:
                self._keywords = [k for k in keywords if k.strip()]
            else:
                default_kws: List[str] = []
                for lang in self._languages:
                    default_kws.extend(TWITTER_FILTER_KEYWORDS.get(lang, [])[:2])
                self._keywords = default_kws

            token = bearer_token or os.environ.get("TWITTER_BEARER_TOKEN", "").strip() or None
            self._mode = "twitter_api_v2" if token else "hasoc_fallback_stream"
            self._stop_event.clear()
            self._running = True
            self._last_error = None
            self._session_id = self.db.create_or_update_stream_session(
                mode=self._mode,
                languages=self._languages,
                keywords=self._keywords,
                status="running",
                tweets_processed=self._processed_count,
            )

            interval_sec = max(0.25, 60.0 / max(50, tweets_per_minute))
            self._thread = threading.Thread(
                target=self._worker,
                args=(token, interval_sec),
                daemon=True,
                name="VaakSetuStreamWorker",
            )
            self._thread.start()
            return self.get_status()

    def stop(self) -> Dict[str, Any]:
        """Stop the background stream worker cleanly."""
        with self._lock:
            self._stop_event.set()
            self._running = False
            if self._session_id is not None:
                avg_lat = sum(self._latencies) / len(self._latencies) if self._latencies else 0.0
                self.db.create_or_update_stream_session(
                    mode=self._mode,
                    languages=self._languages,
                    keywords=self._keywords,
                    status="stopped",
                    tweets_processed=self._processed_count,
                    avg_latency_ms=round(avg_lat, 2),
                    session_id=self._session_id,
                )
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        return self.get_status()


_STREAM_MANAGER: Optional[LiveStreamManager] = None
_STREAM_LOCK = threading.Lock()


def get_stream_manager() -> LiveStreamManager:
    global _STREAM_MANAGER
    with _STREAM_LOCK:
        if _STREAM_MANAGER is None:
            _STREAM_MANAGER = LiveStreamManager()
        return _STREAM_MANAGER
