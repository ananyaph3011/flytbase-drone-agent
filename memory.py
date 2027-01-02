import json
import sqlite3
import time
from datetime import datetime
from typing import Dict, List, Tuple

import faiss
from sentence_transformers import SentenceTransformer

DB_PATH = "drone_agent.db"


class DroneMemory:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.indexed_frames: List[Dict] = []
        self.index = None
        self.search_latencies_ms: List[float] = []

    def _init_db(self):
        cur = self.conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS frames (
                frame_id INTEGER PRIMARY KEY,
                timestamp TEXT,
                zone TEXT,
                altitude_m REAL,
                lighting TEXT,
                objects TEXT,
                description TEXT,
                confidence REAL,
                fallback_triggered INTEGER DEFAULT 0
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER,
                timestamp TEXT,
                zone TEXT,
                severity TEXT,
                object_label TEXT,
                reason TEXT,
                suppressed INTEGER DEFAULT 0
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                zone TEXT,
                object_label TEXT,
                marked_at TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS pending_actions (
                action_id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER,
                timestamp TEXT,
                zone TEXT,
                action_type TEXT,
                parameters TEXT,
                reason TEXT,
                status TEXT DEFAULT 'PENDING_APPROVAL'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS agent_traces (
                trace_id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER,
                agent_name TEXT,
                input_summary TEXT,
                tool_called TEXT,
                decision TEXT,
                latency_ms REAL,
                fallback_triggered INTEGER DEFAULT 0,
                logged_at TEXT
            )
        """)
        self.conn.commit()

    def clear_run_tables(self):
        cur = self.conn.cursor()
        for table in ("frames", "alerts", "pending_actions", "agent_traces"):
            cur.execute(f"DELETE FROM {table}")
        self.conn.commit()
        self.indexed_frames = []
        self.index = None

    def save_frame(self, frame: Dict):
        cur = self.conn.cursor()
        cur.execute("""
            INSERT OR REPLACE INTO frames
            (frame_id, timestamp, zone, altitude_m, lighting, objects, description, confidence, fallback_triggered)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            frame["frame_id"],
            frame["timestamp"],
            frame["zone"],
            frame["altitude_m"],
            frame["lighting"],
            json.dumps(frame["objects"]),
            frame["description"],
            frame["confidence"],
            int(frame.get("fallback_triggered", False)),
        ))
        self.conn.commit()

    def log_trace(self, frame_id: int, agent_name: str, input_summary: str,
                  tool_called: str, decision: str, latency_ms: float, fallback: bool = False):
        cur = self.conn.cursor()
        cur.execute("""
            INSERT INTO agent_traces
            (frame_id, agent_name, input_summary, tool_called, decision, latency_ms, fallback_triggered, logged_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            frame_id, agent_name, input_summary, tool_called, decision,
            round(latency_ms, 2), int(fallback), datetime.now().isoformat(timespec="seconds")
        ))
        self.conn.commit()

    def is_suppressed(self, zone: str, object_label: str) -> bool:
        cur = self.conn.cursor()
        cur.execute(
            "SELECT 1 FROM feedback WHERE zone = ? AND object_label = ? LIMIT 1",
            (zone, object_label),
        )
        return cur.fetchone() is not None

    def save_alert(self, frame_id: int, timestamp: str, zone: str, severity: str,
                   object_label: str, reason: str, suppressed: bool = False):
        cur = self.conn.cursor()
        cur.execute("""
            INSERT INTO alerts (frame_id, timestamp, zone, severity, object_label, reason, suppressed)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (frame_id, timestamp, zone, severity, object_label, reason, int(suppressed)))
        self.conn.commit()

    def save_pending_action(self, frame_id: int, timestamp: str, zone: str,
                            action_type: str, parameters: Dict, reason: str):
        cur = self.conn.cursor()
        cur.execute("""
            INSERT INTO pending_actions (frame_id, timestamp, zone, action_type, parameters, reason, status)
            VALUES (?, ?, ?, ?, ?, ?, 'PENDING_APPROVAL')
        """, (frame_id, timestamp, zone, action_type, json.dumps(parameters), reason))
        self.conn.commit()

    def resolve_action(self, action_id: int, status: str):
        cur = self.conn.cursor()
        cur.execute("UPDATE pending_actions SET status = ? WHERE action_id = ?", (status, action_id))
        self.conn.commit()

    def mark_false_positive(self, zone: str, object_label: str):
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO feedback (zone, object_label, marked_at) VALUES (?, ?, ?)",
            (zone, object_label, datetime.now().isoformat(timespec="seconds")),
        )
        cur.execute(
            "UPDATE alerts SET suppressed = 1 WHERE zone = ? AND object_label = ?",
            (zone, object_label),
        )
        self.conn.commit()

    def build_vector_index(self, frames: List[Dict]):
        self.indexed_frames = frames
        texts = [
            f"Frame {f['frame_id']} at {f['timestamp']} in {f['zone']}: {f['description']} Objects: {', '.join(f['objects'])}"
            for f in frames
        ]
        vecs = self.embedder.encode(texts, normalize_embeddings=True).astype("float32")
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

    def search_semantic(self, query: str, top_k: int = 5) -> Tuple[List[Dict], float]:
        if not query.strip() or self.index is None:
            return [], 0.0
        t0 = time.perf_counter()
        q_vec = self.embedder.encode([query], normalize_embeddings=True).astype("float32")
        scores, indices = self.index.search(q_vec, min(top_k, len(self.indexed_frames)))
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        self.search_latencies_ms.append(latency_ms)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                item = dict(self.indexed_frames[idx])
                item["score"] = round(float(score), 3)
                results.append(item)
        return results, latency_ms

    def search_keyword(self, query: str) -> Tuple[List[Dict], float]:
        t0 = time.perf_counter()
        cur = self.conn.cursor()
        like_q = f"%{query.strip()}%"
        cur.execute(
            "SELECT * FROM frames WHERE description LIKE ? OR objects LIKE ? OR zone LIKE ?",
            (like_q, like_q, like_q),
        )
        rows = [dict(r) for r in cur.fetchall()]
        for r in rows:
            r["objects"] = json.loads(r["objects"])
        return rows, round((time.perf_counter() - t0) * 1000, 2)

    def get_all(self, table: str) -> List[Dict]:
        cur = self.conn.cursor()
        cur.execute(f"SELECT * FROM {table}")
        rows = [dict(r) for r in cur.fetchall()]
        if table == "frames":
            for r in rows:
                r["objects"] = json.loads(r["objects"])
        elif table == "pending_actions":
            for r in rows:
                r["parameters"] = json.loads(r["parameters"])
        return rows

    def avg_search_latency_ms(self) -> float:
        if not self.search_latencies_ms:
            return 0.0
        return round(sum(self.search_latencies_ms) / len(self.search_latencies_ms), 2)
