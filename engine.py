"""Lightweight, edge-ready backend engine for the Drone Security Analyst Agent.

No LangChain, no LangGraph. Combines:
- SQLite logger (frames, alerts, false-positive feedback)
- Perception reliability check (altitude & lighting)
- Deterministic security rule engine (HIGH, MEDIUM, WARNING)
- Forensic semantic search index (FAISS + sentence-transformers/all-MiniLM-L6-v2,
  with a deterministic TF-IDF fallback if optional ML packages are unavailable)
- One-sentence summary & grounded follow-up Q&A via direct Gemini REST API call
  with a rule-based fallback when GEMINI_API_KEY is not configured.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests

# Optional heavy ML dependencies for edge semantic search
try:
    import faiss  # type: ignore
    from sentence_transformers import SentenceTransformer  # type: ignore

    _HAS_FAISS_MINILM = True
except ImportError:
    faiss = None  # type: ignore
    SentenceTransformer = None  # type: ignore
    _HAS_FAISS_MINILM = False

# Optional fallback vectorizer for environments without FAISS/sentence-transformers
try:
    from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
    from sklearn.metrics.pairwise import cosine_similarity  # type: ignore

    _HAS_SKLEARN = True
except ImportError:
    TfidfVectorizer = None  # type: ignore
    cosine_similarity = None  # type: ignore
    _HAS_SKLEARN = False

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_FRAMES_PATH = BASE_DIR / "frames.json"
DEFAULT_DB_PATH = BASE_DIR / "drone_agent.db"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-2.0-flash"
GEMINI_ENDPOINT = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
)

RESTRICTED_NIGHT_ZONES = {"main_gate", "garage"}
HIGH_ALTITUDE_THRESHOLD_M = 40.0
LOITERING_MIN_CONSECUTIVE_FRAMES = 3


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_hhmm(timestamp: str) -> tuple[int, int]:
    """Parse 'HH:MM' into (hour, minute)."""
    parts = timestamp.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid timestamp format: {timestamp!r} (expected HH:MM)")
    return int(parts[0]), int(parts[1])


def is_night_window(timestamp: str) -> bool:
    """Return True if timestamp falls within 22:00–05:00 (inclusive)."""
    hour, minute = _parse_hhmm(timestamp)
    if hour >= 22 or hour < 5:
        return True
    if hour == 5 and minute == 0:
        return True
    return False


def evaluate_perception(frame: dict[str, Any]) -> dict[str, Any]:
    """Check altitude & lighting reliability and attach warning flag + confidence.

    Flags `perception_warning = True` when `altitude_m > 40` or `lighting == "low"`.
    """
    altitude = float(frame.get("altitude_m", 0.0))
    lighting = str(frame.get("lighting", "day")).strip().lower()

    reasons: list[str] = []
    confidence = 0.95

    if altitude > HIGH_ALTITUDE_THRESHOLD_M:
        reasons.append(f"high_altitude (>{HIGH_ALTITUDE_THRESHOLD_M:.0f}m: {altitude:.1f}m)")
        altitude_penalty = 0.25 + min(0.15, (altitude - HIGH_ALTITUDE_THRESHOLD_M) * 0.01)
        confidence -= altitude_penalty

    if lighting == "low":
        reasons.append("low_lighting")
        confidence -= 0.25
    elif lighting == "dusk":
        confidence -= 0.08

    confidence = round(max(0.20, min(0.99, confidence)), 2)
    return {
        "perception_warning": bool(reasons),
        "confidence": confidence,
        "perception_reasons": reasons,
    }


def _get_gemini_api_key() -> str | None:
    """Read GEMINI_API_KEY from environment or Streamlit secrets without failing."""
    env_key = os.environ.get("GEMINI_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip()

    try:
        import streamlit as st  # type: ignore

        secret_key = st.secrets.get("GEMINI_API_KEY")
        if secret_key and str(secret_key).strip():
            return str(secret_key).strip()
    except Exception:
        pass
    return None


def _call_gemini(prompt: str, timeout_s: float = 15.0) -> str | None:
    """Make a single direct REST call to Gemini. Returns None if unavailable or failed."""
    api_key = _get_gemini_api_key()
    if not api_key:
        return None

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 256},
    }
    try:
        resp = requests.post(
            GEMINI_ENDPOINT,
            params={"key": api_key},
            json=payload,
            timeout=timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return None
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts).strip()
        return text or None
    except Exception:
        return None


class DroneSQLiteLogger:
    """SQLite persistence for frames, alerts, and false-positive feedback."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS frames (
                frame_id INTEGER PRIMARY KEY,
                timestamp TEXT NOT NULL,
                zone TEXT NOT NULL,
                altitude_m REAL NOT NULL,
                lighting TEXT NOT NULL,
                objects_json TEXT NOT NULL,
                description TEXT NOT NULL,
                perception_warning INTEGER NOT NULL DEFAULT 0,
                confidence REAL NOT NULL DEFAULT 0.95,
                perception_reasons_json TEXT NOT NULL DEFAULT '[]'
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                zone TEXT NOT NULL,
                object_label TEXT NOT NULL,
                severity TEXT NOT NULL,
                rule_name TEXT NOT NULL,
                message TEXT NOT NULL,
                altitude_m REAL NOT NULL,
                lighting TEXT NOT NULL,
                perception_warning INTEGER NOT NULL DEFAULT 0,
                confidence REAL NOT NULL DEFAULT 0.95,
                perception_reasons_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                UNIQUE(frame_id, rule_name, object_label)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS false_positive_feedback (
                feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                zone TEXT NOT NULL,
                object_label TEXT NOT NULL,
                marked_at TEXT NOT NULL,
                alert_id INTEGER,
                reason TEXT NOT NULL DEFAULT ''
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_fp_zone_label
            ON false_positive_feedback(LOWER(zone), LOWER(object_label))
            """
        )
        self.conn.commit()

    def upsert_frame(self, frame: dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT INTO frames (
                frame_id, timestamp, zone, altitude_m, lighting,
                objects_json, description, perception_warning,
                confidence, perception_reasons_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(frame_id) DO UPDATE SET
                timestamp = excluded.timestamp,
                zone = excluded.zone,
                altitude_m = excluded.altitude_m,
                lighting = excluded.lighting,
                objects_json = excluded.objects_json,
                description = excluded.description,
                perception_warning = excluded.perception_warning,
                confidence = excluded.confidence,
                perception_reasons_json = excluded.perception_reasons_json
            """,
            (
                int(frame["frame_id"]),
                str(frame["timestamp"]),
                str(frame["zone"]),
                float(frame["altitude_m"]),
                str(frame["lighting"]),
                json.dumps(list(frame.get("objects", []))),
                str(frame.get("description", "")),
                1 if frame.get("perception_warning") else 0,
                float(frame.get("confidence", 0.95)),
                json.dumps(list(frame.get("perception_reasons", []))),
            ),
        )
        self.conn.commit()

    def get_frames(self, zone: str | None = None) -> list[dict[str, Any]]:
        if zone:
            rows = self.conn.execute(
                "SELECT * FROM frames WHERE zone = ? ORDER BY frame_id ASC",
                (zone,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM frames ORDER BY frame_id ASC"
            ).fetchall()
        return [self._row_to_frame(r) for r in rows]

    def get_frames_by_ids(self, frame_ids: list[int]) -> list[dict[str, Any]]:
        if not frame_ids:
            return []
        placeholders = ",".join("?" for _ in frame_ids)
        rows = self.conn.execute(
            f"SELECT * FROM frames WHERE frame_id IN ({placeholders}) ORDER BY frame_id ASC",
            [int(fid) for fid in frame_ids],
        ).fetchall()
        return [self._row_to_frame(r) for r in rows]

    def get_frames_by_object(self, object_label: str) -> list[dict[str, Any]]:
        target = object_label.strip().lower()
        return [
            f
            for f in self.get_frames()
            if any(str(obj).strip().lower() == target for obj in f["objects"])
        ]

    def is_suppressed(self, zone: str, object_label: str) -> bool:
        row = self.conn.execute(
            """
            SELECT 1 FROM false_positive_feedback
            WHERE LOWER(zone) = LOWER(?) AND LOWER(object_label) = LOWER(?)
            LIMIT 1
            """,
            (zone.strip(), object_label.strip()),
        ).fetchone()
        return row is not None

    def add_false_positive_feedback(
        self,
        zone: str,
        object_label: str,
        alert_id: int | None = None,
        reason: str = "operator_marked_false_positive",
    ) -> dict[str, Any]:
        marked_at = _utc_now_iso()
        cur = self.conn.execute(
            """
            INSERT INTO false_positive_feedback (zone, object_label, marked_at, alert_id, reason)
            VALUES (?, ?, ?, ?, ?)
            """,
            (zone.strip(), object_label.strip(), marked_at, alert_id, reason),
        )
        # Update matching existing alerts to false_positive
        if alert_id is not None:
            self.conn.execute(
                "UPDATE alerts SET status = 'false_positive' WHERE alert_id = ?",
                (int(alert_id),),
            )
        self.conn.execute(
            """
            UPDATE alerts
            SET status = 'false_positive'
            WHERE LOWER(zone) = LOWER(?)
              AND LOWER(object_label) = LOWER(?)
              AND severity IN ('HIGH', 'MEDIUM')
            """,
            (zone.strip(), object_label.strip()),
        )
        self.conn.commit()
        return {
            "feedback_id": cur.lastrowid,
            "zone": zone.strip(),
            "object_label": object_label.strip(),
            "marked_at": marked_at,
            "alert_id": alert_id,
            "reason": reason,
        }

    def get_false_positive_feedback(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM false_positive_feedback ORDER BY feedback_id DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def upsert_alert(self, alert: dict[str, Any]) -> bool:
        """Insert an alert if it doesn't already exist; return True if newly inserted."""
        cur = self.conn.execute(
            """
            INSERT INTO alerts (
                frame_id, timestamp, zone, object_label, severity,
                rule_name, message, altitude_m, lighting,
                perception_warning, confidence, perception_reasons_json,
                status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(frame_id, rule_name, object_label) DO NOTHING
            """,
            (
                int(alert["frame_id"]),
                str(alert["timestamp"]),
                str(alert["zone"]),
                str(alert["object_label"]),
                str(alert["severity"]),
                str(alert["rule_name"]),
                str(alert["message"]),
                float(alert["altitude_m"]),
                str(alert["lighting"]),
                1 if alert.get("perception_warning") else 0,
                float(alert.get("confidence", 0.95)),
                json.dumps(list(alert.get("perception_reasons", []))),
                str(alert.get("status", "active")),
                _utc_now_iso(),
            ),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def update_alert_message(
        self, frame_id: int, rule_name: str, object_label: str, message: str
    ) -> None:
        self.conn.execute(
            """
            UPDATE alerts
            SET message = ?
            WHERE frame_id = ? AND rule_name = ? AND object_label = ?
            """,
            (message, int(frame_id), rule_name, object_label),
        )
        self.conn.commit()

    def get_alerts(
        self, severity: str | None = None, status: str | None = None
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if severity:
            clauses.append("severity = ?")
            params.append(severity.upper())
        if status:
            clauses.append("status = ?")
            params.append(status.lower())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.conn.execute(
            f"""
            SELECT * FROM alerts {where}
            ORDER BY
                CASE status WHEN 'active' THEN 0 ELSE 1 END,
                CASE severity WHEN 'HIGH' THEN 0 WHEN 'MEDIUM' THEN 1 ELSE 2 END,
                frame_id DESC
            """,
            params,
        ).fetchall()
        return [self._row_to_alert(r) for r in rows]

    def mark_alert_false_positive(
        self, alert_id: int, reason: str = "operator_marked_false_positive"
    ) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM alerts WHERE alert_id = ?", (int(alert_id),)
        ).fetchone()
        if row is None:
            return None
        return self.add_false_positive_feedback(
            zone=row["zone"],
            object_label=row["object_label"],
            alert_id=int(alert_id),
            reason=reason,
        )

    def clear_alerts(self) -> None:
        self.conn.execute("DELETE FROM alerts")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    @staticmethod
    def _row_to_frame(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "frame_id": int(row["frame_id"]),
            "timestamp": row["timestamp"],
            "zone": row["zone"],
            "altitude_m": float(row["altitude_m"]),
            "lighting": row["lighting"],
            "objects": json.loads(row["objects_json"]),
            "description": row["description"],
            "perception_warning": bool(row["perception_warning"]),
            "confidence": float(row["confidence"]),
            "perception_reasons": json.loads(row["perception_reasons_json"]),
        }

    @staticmethod
    def _row_to_alert(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "alert_id": int(row["alert_id"]),
            "frame_id": int(row["frame_id"]),
            "timestamp": row["timestamp"],
            "zone": row["zone"],
            "object_label": row["object_label"],
            "severity": row["severity"],
            "rule_name": row["rule_name"],
            "message": row["message"],
            "altitude_m": float(row["altitude_m"]),
            "lighting": row["lighting"],
            "perception_warning": bool(row["perception_warning"]),
            "confidence": float(row["confidence"]),
            "perception_reasons": json.loads(row["perception_reasons_json"]),
            "status": row["status"],
            "created_at": row["created_at"],
        }


class ForensicSearchIndex:
    """Semantic search index over drone patrol frames.

    Primary backend: FAISS (IndexFlatIP) + sentence-transformers/all-MiniLM-L6-v2.
    Fallback backend: scikit-learn TF-IDF cosine similarity (or token overlap if
    neither library is installed) so edge prototypes remain runnable offline.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        self.frames: list[dict[str, Any]] = []
        self.corpus_texts: list[str] = []
        self.backend: str = "uninitialized"
        self.latencies_ms: list[float] = []

        self._model: Any = None
        self._faiss_index: Any = None
        self._tfidf_vectorizer: Any = None
        self._tfidf_matrix: Any = None

    @staticmethod
    def _frame_to_text(frame: dict[str, Any]) -> str:
        objects_str = ", ".join(str(o) for o in frame.get("objects", []))
        return (
            f"Description: {frame.get('description', '')} | "
            f"Zone: {frame.get('zone', '')} | "
            f"Timestamp: {frame.get('timestamp', '')} | "
            f"Objects: {objects_str} | "
            f"Lighting: {frame.get('lighting', '')}"
        )

    def build(self, frames: list[dict[str, Any]]) -> None:
        self.frames = list(frames)
        self.corpus_texts = [self._frame_to_text(f) for f in self.frames]
        if not self.frames:
            self.backend = "empty"
            return

        if _HAS_FAISS_MINILM:
            try:
                if self._model is None:
                    self._model = SentenceTransformer(self.model_name)
                embeddings = self._model.encode(
                    self.corpus_texts,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                ).astype(np.float32)
                dim = embeddings.shape[1]
                index = faiss.IndexFlatIP(dim)
                index.add(embeddings)
                self._faiss_index = index
                # Warm up query path once so initial latency excludes lazy init
                _ = self._model.encode(
                    ["warmup"], convert_to_numpy=True, normalize_embeddings=True
                )
                self.backend = "faiss_minilm"
                return
            except Exception:
                # Fall through cleanly to offline lexical index
                self._faiss_index = None

        if _HAS_SKLEARN:
            self._tfidf_vectorizer = TfidfVectorizer(
                stop_words="english", ngram_range=(1, 2)
            )
            self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(self.corpus_texts)
            self.backend = "tfidf_fallback"
        else:
            self.backend = "token_overlap_fallback"

    def search_frames(self, query: str, top_k: int = 5) -> dict[str, Any]:
        """Search indexed frames and return matches + exact latency in milliseconds."""
        query = (query or "").strip()
        if not query or not self.frames:
            return {
                "query": query,
                "results": [],
                "latency_ms": 0.0,
                "backend": self.backend,
            }

        k = max(1, min(int(top_k), len(self.frames)))
        t0 = time.perf_counter()

        results: list[dict[str, Any]] = []
        if self.backend == "faiss_minilm" and self._faiss_index is not None:
            q_emb = self._model.encode(
                [query], convert_to_numpy=True, normalize_embeddings=True
            ).astype(np.float32)
            scores, indices = self._faiss_index.search(q_emb, k)
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0:
                    continue
                item = dict(self.frames[int(idx)])
                item["score"] = round(float(score), 4)
                results.append(item)

        elif self.backend == "tfidf_fallback" and self._tfidf_matrix is not None:
            q_vec = self._tfidf_vectorizer.transform([query])
            sims = cosine_similarity(q_vec, self._tfidf_matrix).ravel()
            # Tiny domain synonym boost for intuitive queries like "midnight" or "truck"
            q_tokens = set(self._expand_query_tokens(query))
            boosted = sims.copy()
            for i, text in enumerate(self.corpus_texts):
                low = text.lower()
                hits = sum(1 for tok in q_tokens if tok in low)
                if hits:
                    boosted[i] += 0.05 * hits
            top_indices = np.argsort(-boosted)[:k]
            for idx in top_indices:
                item = dict(self.frames[int(idx)])
                item["score"] = round(float(boosted[int(idx)]), 4)
                results.append(item)

        else:
            q_tokens = set(self._expand_query_tokens(query))
            scored: list[tuple[float, dict[str, Any]]] = []
            for frame, text in zip(self.frames, self.corpus_texts):
                t_tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
                overlap = len(q_tokens & t_tokens)
                score = overlap / max(1, len(q_tokens))
                scored.append((score, frame))
            scored.sort(key=lambda pair: (-pair[0], pair[1]["frame_id"]))
            for score, frame in scored[:k]:
                item = dict(frame)
                item["score"] = round(float(score), 4)
                results.append(item)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.latencies_ms.append(latency_ms)
        return {
            "query": query,
            "results": results,
            "latency_ms": latency_ms,
            "backend": self.backend,
        }

    @staticmethod
    def _expand_query_tokens(query: str) -> list[str]:
        tokens = re.findall(r"[a-z0-9]+", query.lower())
        expanded = list(tokens)
        synonyms = {
            "truck": ["f150", "ford", "pickup truck"],
            "midnight": ["00:01", "00:00", "23:45", "night"],
            "night": ["low", "23:", "00:", "midnight"],
            "car": ["sedan", "suv", "hatchback"],
            "person": ["loitering", "foot", "human"],
        }
        for tok in tokens:
            expanded.extend(synonyms.get(tok, []))
        return expanded

    @property
    def avg_latency_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        return round(sum(self.latencies_ms) / len(self.latencies_ms), 2)


class DroneSecurityEngine:
    """End-to-end deterministic drone security analytics backend."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        frames_path: str | Path = DEFAULT_FRAMES_PATH,
        auto_ingest: bool = False,
    ) -> None:
        self.frames_path = Path(frames_path)
        self.logger = DroneSQLiteLogger(db_path=db_path)
        self.search_index = ForensicSearchIndex()
        if auto_ingest and self.frames_path.exists():
            self.load_and_process_frames(self.frames_path)
        else:
            existing = self.logger.get_frames()
            if existing:
                self.search_index.build(existing)

    def load_frames_from_json(self, path: str | Path | None = None) -> list[dict[str, Any]]:
        target = Path(path) if path is not None else self.frames_path
        with target.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, list):
            raise ValueError("frames.json must contain a JSON array of frame objects")
        return data

    def load_and_process_frames(
        self, path: str | Path | None = None, reset_alerts: bool = False
    ) -> dict[str, Any]:
        frames = self.load_frames_from_json(path)
        return self.process_frames(frames, reset_alerts=reset_alerts)

    def process_frames(
        self, frames: list[dict[str, Any]], reset_alerts: bool = False
    ) -> dict[str, Any]:
        """Run perception check, SQLite logging, rule engine, and index build."""
        if reset_alerts:
            self.logger.clear_alerts()

        sorted_frames = sorted(frames, key=lambda f: int(f["frame_id"]))
        enriched_frames: list[dict[str, Any]] = []

        for raw in sorted_frames:
            frame = dict(raw)
            frame["frame_id"] = int(frame["frame_id"])
            frame["altitude_m"] = float(frame["altitude_m"])
            frame["objects"] = [str(o) for o in frame.get("objects", [])]
            perc = evaluate_perception(frame)
            frame.update(perc)
            self.logger.upsert_frame(frame)
            enriched_frames.append(frame)

        all_frames = self.logger.get_frames()
        new_alerts = self._run_rule_engine(all_frames)
        self.search_index.build(all_frames)

        return {
            "frames_processed": len(enriched_frames),
            "total_frames": len(all_frames),
            "new_alerts": new_alerts,
            "alerts": self.logger.get_alerts(),
            "search_backend": self.search_index.backend,
        }

    def _run_rule_engine(self, frames: list[dict[str, Any]]) -> int:
        """Apply deterministic HIGH, MEDIUM, and WARNING rules to ordered frames."""
        inserted = 0

        # Track consecutive frame streaks per normalized object label
        active_streaks: dict[str, list[dict[str, Any]]] = defaultdict(list)
        emitted_streak_anchor: dict[str, int] = {}

        for frame in frames:
            frame_id = int(frame["frame_id"])
            timestamp = frame["timestamp"]
            zone = frame["zone"]
            altitude = float(frame["altitude_m"])
            lighting = frame["lighting"]
            perc_warning = bool(frame["perception_warning"])
            confidence = float(frame["confidence"])
            perc_reasons = list(frame.get("perception_reasons", []))
            objects = [str(o).strip() for o in frame.get("objects", []) if str(o).strip()]
            present_norm = {o.lower(): o for o in objects}

            # Rule 1: HIGH Alert — person in main_gate or garage between 22:00–05:00
            if (
                zone.lower() in RESTRICTED_NIGHT_ZONES
                and is_night_window(timestamp)
                and "person" in present_norm
            ):
                label = present_norm["person"]
                if not self.logger.is_suppressed(zone, label):
                    alert = {
                        "frame_id": frame_id,
                        "timestamp": timestamp,
                        "zone": zone,
                        "object_label": label,
                        "severity": "HIGH",
                        "rule_name": "night_restricted_person",
                        "message": (
                            f"Unauthorized {label} detected in {zone} during night window "
                            f"({timestamp})."
                        ),
                        "altitude_m": altitude,
                        "lighting": lighting,
                        "perception_warning": perc_warning,
                        "confidence": confidence,
                        "perception_reasons": perc_reasons,
                        "status": "active",
                    }
                    if self.logger.upsert_alert(alert):
                        inserted += 1

            # Rule 2: MEDIUM Alert — same object/vehicle in >= 3 consecutive frames
            ended_labels = set(active_streaks.keys()) - set(present_norm.keys())
            for ended in ended_labels:
                active_streaks.pop(ended, None)
                emitted_streak_anchor.pop(ended, None)

            for norm_label, display_label in present_norm.items():
                streak = active_streaks[norm_label]
                if streak and int(streak[-1]["frame_id"]) != frame_id - 1:
                    streak.clear()
                    emitted_streak_anchor.pop(norm_label, None)
                streak.append(frame)

                if len(streak) >= LOITERING_MIN_CONSECUTIVE_FRAMES:
                    start_frame = streak[0]
                    start_ts = start_frame["timestamp"]
                    msg = (
                        f"Loitering detected: '{display_label}' present in {len(streak)} "
                        f"consecutive frames ({start_ts}–{timestamp}) near {zone}."
                    )
                    if norm_label not in emitted_streak_anchor:
                        if not self.logger.is_suppressed(zone, display_label):
                            anchor_id = frame_id
                            alert = {
                                "frame_id": anchor_id,
                                "timestamp": timestamp,
                                "zone": zone,
                                "object_label": display_label,
                                "severity": "MEDIUM",
                                "rule_name": "loitering_consecutive_frames",
                                "message": msg,
                                "altitude_m": altitude,
                                "lighting": lighting,
                                "perception_warning": perc_warning,
                                "confidence": confidence,
                                "perception_reasons": perc_reasons,
                                "status": "active",
                            }
                            if self.logger.upsert_alert(alert):
                                inserted += 1
                            emitted_streak_anchor[norm_label] = anchor_id
                    else:
                        self.logger.update_alert_message(
                            emitted_streak_anchor[norm_label],
                            "loitering_consecutive_frames",
                            display_label,
                            msg,
                        )

            # Rule 3: WARNING — low perception reliability (altitude > 40m or low light)
            if perc_warning:
                reasons_str = ", ".join(perc_reasons) if perc_reasons else "low reliability"
                alert = {
                    "frame_id": frame_id,
                    "timestamp": timestamp,
                    "zone": zone,
                    "object_label": "perception",
                    "severity": "WARNING",
                    "rule_name": "low_perception_reliability",
                    "message": (
                        f"Perception reliability warning at {zone} ({timestamp}): "
                        f"{reasons_str}. Confidence reduced to {confidence:.2f}."
                    ),
                    "altitude_m": altitude,
                    "lighting": lighting,
                    "perception_warning": True,
                    "confidence": confidence,
                    "perception_reasons": perc_reasons,
                    "status": "active",
                }
                if self.logger.upsert_alert(alert):
                    inserted += 1

        return inserted

    def search_frames(self, query: str, top_k: int = 5) -> dict[str, Any]:
        return self.search_index.search_frames(query=query, top_k=top_k)

    def mark_false_positive(
        self, alert_id: int, reason: str = "operator_marked_false_positive"
    ) -> dict[str, Any] | None:
        return self.logger.mark_alert_false_positive(alert_id=alert_id, reason=reason)

    def get_kpis(self) -> dict[str, Any]:
        frames = self.logger.get_frames()
        active_alerts = self.logger.get_alerts(status="active")
        high_alerts = [a for a in active_alerts if a["severity"] == "HIGH"]
        return {
            "total_frames": len(frames),
            "active_alerts": len(active_alerts),
            "high_alerts": len(high_alerts),
            "avg_search_latency_ms": self.search_index.avg_latency_ms,
        }

    def get_repeated_objects(self, min_count: int = 2) -> list[dict[str, Any]]:
        """Return objects seen in at least `min_count` frames with exact timestamps."""
        occurrences: dict[str, list[dict[str, Any]]] = defaultdict(list)
        display_names: dict[str, str] = {}
        for frame in self.logger.get_frames():
            for obj in frame["objects"]:
                norm = obj.strip().lower()
                if not norm:
                    continue
                display_names.setdefault(norm, obj.strip())
                occurrences[norm].append(frame)

        repeated: list[dict[str, Any]] = []
        for norm, frame_list in occurrences.items():
            if len(frame_list) >= min_count:
                # Count distinct visits (non-consecutive groups)
                distinct_visits = 1
                for prev, curr in zip(frame_list, frame_list[1:]):
                    if int(curr["frame_id"]) != int(prev["frame_id"]) + 1:
                        distinct_visits += 1
                repeated.append(
                    {
                        "object_label": display_names[norm],
                        "frame_count": len(frame_list),
                        "distinct_visits": distinct_visits,
                        "frame_ids": [int(f["frame_id"]) for f in frame_list],
                        "timestamps": [f["timestamp"] for f in frame_list],
                        "zones": sorted({f["zone"] for f in frame_list}),
                    }
                )
        repeated.sort(key=lambda x: (-x["distinct_visits"], -x["frame_count"], x["object_label"]))
        return repeated

    def generate_one_sentence_summary(self) -> str:
        """Generate a concise one-sentence security summary with Gemini or fallback."""
        frames = self.logger.get_frames()
        if not frames:
            return "No patrol frames have been ingested yet."

        active_alerts = self.logger.get_alerts(status="active")
        high_alerts = [a for a in active_alerts if a["severity"] == "HIGH"]
        med_alerts = [a for a in active_alerts if a["severity"] == "MEDIUM"]
        warn_alerts = [a for a in active_alerts if a["severity"] == "WARNING"]

        top_context = []
        for a in (high_alerts + med_alerts)[:5]:
            top_context.append(
                f"Frame {a['frame_id']} ({a['timestamp']}, {a['zone']}): "
                f"[{a['severity']}] {a['message']}"
            )
        prompt = (
            "You are a drone security analyst. Summarize the patrol below in EXACTLY ONE "
            "concise, factual sentence mentioning key threats, repeated vehicles, and "
            "perception warnings.\n"
            f"Total frames: {len(frames)} | High alerts: {len(high_alerts)} | "
            f"Medium alerts: {len(med_alerts)} | Perception warnings: {len(warn_alerts)}\n"
            f"Key events:\n" + "\n".join(top_context)
        )
        llm_text = _call_gemini(prompt)
        if llm_text:
            # Ensure a single clean sentence
            first_line = " ".join(llm_text.splitlines()).strip()
            return first_line

        # Deterministic rule-based fallback
        repeated_non_consec = [
            r for r in self.get_repeated_objects(min_count=2) if r["distinct_visits"] >= 2
        ]
        # Prefer highlighting repeated non-person objects/vehicles alongside person alerts
        non_person_repeats = [
            r for r in repeated_non_consec if r["object_label"].lower() != "person"
        ]
        repeat_clause = ""
        if non_person_repeats:
            r0 = non_person_repeats[0]
            ts_str = " and ".join(r0["timestamps"][:2])
            repeat_clause = (
                f", a {r0['object_label']} entered {r0['distinct_visits']} times ({ts_str})"
            )
        elif repeated_non_consec:
            r0 = repeated_non_consec[0]
            ts_str = " and ".join(r0["timestamps"][:2])
            repeat_clause = (
                f", a {r0['object_label']} entered {r0['distinct_visits']} times ({ts_str})"
            )

        return (
            f"Across {len(frames)} patrol frames, the drone logged {len(high_alerts)} HIGH "
            f"night-intrusion alert(s), {len(med_alerts)} MEDIUM loitering alert(s)"
            f"{repeat_clause}, and {len(warn_alerts)} perception-reliability warning(s)."
        )

    def answer_followup_question(self, question: str) -> dict[str, Any]:
        """Answer a natural-language analyst question grounded in SQLite/FAISS evidence."""
        t0 = time.perf_counter()
        question = (question or "").strip()
        if not question:
            return {
                "answer": "Please enter a question about the patrol log.",
                "evidence_frame_ids": [],
                "evidence_frames": [],
                "source": "fallback",
                "latency_ms": 0.0,
            }

        q_low = question.lower()
        all_frames = self.logger.get_frames()
        repeated = self.get_repeated_objects(min_count=2)
        search_res = self.search_frames(question, top_k=5)
        evidence_frames: list[dict[str, Any]] = list(search_res["results"])

        # Enrich evidence for structured questions like "entered twice" or "loitering"
        if any(kw in q_low for kw in ["twice", "entered twice", "repeated", "multiple times", "again"]):
            extra_ids: list[int] = []
            for r in repeated:
                if r["distinct_visits"] >= 2:
                    extra_ids.extend(r["frame_ids"])
            if extra_ids:
                existing_ids = {f["frame_id"] for f in evidence_frames}
                for f in self.logger.get_frames_by_ids(extra_ids):
                    if f["frame_id"] not in existing_ids:
                        evidence_frames.insert(0, f)
                        existing_ids.add(f["frame_id"])

        evidence_frames = evidence_frames[:6]
        evidence_ids = sorted({int(f["frame_id"]) for f in evidence_frames})

        context_lines = [
            f"Frame {f['frame_id']} | {f['timestamp']} | zone={f['zone']} | "
            f"alt={f['altitude_m']}m | light={f['lighting']} | "
            f"objects={f['objects']} | {f['description']}"
            for f in evidence_frames
        ]
        prompt = (
            "You are a factual Drone Security Analyst Agent. Answer the operator's question "
            "using ONLY the patrol frames below, and explicitly cite frame IDs.\n\n"
            f"Question: {question}\n\n"
            f"Evidence Frames:\n" + "\n".join(context_lines)
        )
        llm_answer = _call_gemini(prompt)
        if llm_answer:
            return {
                "answer": llm_answer,
                "evidence_frame_ids": evidence_ids,
                "evidence_frames": evidence_frames,
                "source": "gemini",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # Clean deterministic rule-based fallback
        answer, fallback_ids = self._rule_based_answer(q_low, all_frames, repeated, evidence_frames)
        fallback_frames = self.logger.get_frames_by_ids(fallback_ids)
        return {
            "answer": answer,
            "evidence_frame_ids": sorted(fallback_ids),
            "evidence_frames": fallback_frames,
            "source": "fallback",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _rule_based_answer(
        self,
        q_low: str,
        all_frames: list[dict[str, Any]],
        repeated: list[dict[str, Any]],
        evidence_frames: list[dict[str, Any]],
    ) -> tuple[str, list[int]]:
        # 1. Repeated / "entered twice" queries
        if any(kw in q_low for kw in ["twice", "multiple times", "repeated", "again", "how many times"]):
            multi_visit = [r for r in repeated if r["distinct_visits"] >= 2]
            if multi_visit:
                parts = []
                ids: list[int] = []
                for r in multi_visit:
                    ts_list = ", ".join(r["timestamps"])
                    zone_list = ", ".join(r["zones"])
                    fid_list = ", ".join(str(i) for i in r["frame_ids"])
                    parts.append(
                        f"{r['object_label']} entered {r['distinct_visits']} distinct times "
                        f"at {ts_list} in {zone_list} (frames {fid_list})"
                    )
                    ids.extend(r["frame_ids"])
                return (
                    "Objects entering multiple times today: " + "; ".join(parts) + ".",
                    sorted(set(ids)),
                )
            return "No objects made multiple distinct entries in the current patrol log.", []

        # 2. Loitering / consecutive frames queries
        if any(kw in q_low for kw in ["loiter", "linger", "consecutive", "pacing"]):
            med_alerts = self.logger.get_alerts(severity="MEDIUM")
            if med_alerts:
                ids_set: set[int] = set()
                for alert in med_alerts:
                    label = alert["object_label"].strip().lower()
                    # Find the consecutive streak containing the alert's frame_id
                    matching = [
                        f for f in all_frames if label in [o.lower() for o in f["objects"]]
                    ]
                    streak: list[int] = []
                    for f in matching:
                        fid = int(f["frame_id"])
                        if not streak or fid == streak[-1] + 1:
                            streak.append(fid)
                        else:
                            if alert["frame_id"] in streak:
                                break
                            streak = [fid]
                    if alert["frame_id"] in streak:
                        ids_set.update(streak)
                    else:
                        ids_set.add(int(alert["frame_id"]))
                ids = sorted(ids_set)
                summary = " ".join(a["message"] for a in med_alerts)
                return f"{summary} Evidence frames: {ids}.", ids

        # 3. Perception / altitude / lighting reliability queries
        if any(kw in q_low for kw in ["altitude", "warning", "perception", "low light", "reliability", "40m"]):
            warn_frames = [f for f in all_frames if f["perception_warning"]]
            ids = [f["frame_id"] for f in warn_frames]
            details = [
                f"frame {f['frame_id']} ({f['timestamp']}, {f['zone']}, {f['altitude_m']}m, {f['lighting']})"
                for f in warn_frames[:5]
            ]
            suffix = f" (+{len(warn_frames) - 5} more)" if len(warn_frames) > 5 else ""
            return (
                f"{len(warn_frames)} frame(s) triggered perception-reliability warnings: "
                + "; ".join(details)
                + suffix
                + ".",
                ids,
            )

        # 4. High alerts / night intruder / midnight queries
        if any(kw in q_low for kw in ["high alert", "midnight", "intruder", "unauthorized", "threat"]):
            high_alerts = self.logger.get_alerts(severity="HIGH")
            if high_alerts:
                ids = sorted({a["frame_id"] for a in high_alerts})
                ts = ", ".join(sorted({a["timestamp"] for a in high_alerts}))
                zones = ", ".join(sorted({a["zone"] for a in high_alerts}))
                return (
                    f"{len(high_alerts)} HIGH alert(s) were triggered in {zones} at {ts} "
                    f"(frames {ids}).",
                    ids,
                )
            return "No HIGH severity alerts were recorded in the patrol log.", []

        # 5. Generic grounded semantic fallback
        if not evidence_frames:
            return "No matching patrol frames were found for that question.", []
        top = evidence_frames[:3]
        ids = [int(f["frame_id"]) for f in top]
        bullets = [
            f"Frame {f['frame_id']} ({f['timestamp']}, {f['zone']}): {f['description']}"
            for f in top
        ]
        return "Most relevant patrol observations: " + " | ".join(bullets), ids


# Convenience module-level singleton helpers matching requested API names
_default_engine: DroneSecurityEngine | None = None


def _get_default_engine() -> DroneSecurityEngine:
    global _default_engine
    if _default_engine is None:
        _default_engine = DroneSecurityEngine(auto_ingest=True)
    return _default_engine


def generate_one_sentence_summary(engine: DroneSecurityEngine | None = None) -> str:
    """Module-level wrapper returning a one-sentence patrol summary."""
    target = engine if engine is not None else _get_default_engine()
    return target.generate_one_sentence_summary()


def answer_followup_question(
    question: str, engine: DroneSecurityEngine | None = None
) -> dict[str, Any]:
    """Module-level wrapper returning grounded answer + evidence frame IDs."""
    target = engine if engine is not None else _get_default_engine()
    return target.answer_followup_question(question)
