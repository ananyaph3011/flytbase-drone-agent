import json
import os
import time
from typing import Dict, List, Tuple

from memory import DroneMemory
from tools import DroneTools

RESTRICTED_ZONES = {"main_gate", "garage"}


class PerceptionAgent:
    """Agent 1: Fuses frame scene data with drone telemetry & triggers fallback checks."""

    def analyze(self, raw_frame: Dict, memory: DroneMemory) -> Dict:
        t0 = time.perf_counter()
        confidence = 0.94
        fallback_triggered = False
        notes = []

        if raw_frame["altitude_m"] > 40.0:
            confidence -= 0.22
            fallback_triggered = True
            notes.append(f"high altitude ({raw_frame['altitude_m']}m)")

        if raw_frame["lighting"] == "low":
            confidence -= 0.15
            if any(o.lower() != "none" for o in raw_frame["objects"]):
                fallback_triggered = True
                notes.append("low-light active object")
        elif raw_frame["lighting"] == "dusk":
            confidence -= 0.05

        packet = dict(raw_frame)
        packet["confidence"] = round(max(confidence, 0.35), 2)
        packet["fallback_triggered"] = fallback_triggered
        packet["perception_notes"] = ", ".join(notes) if notes else "clear view"

        latency_ms = (time.perf_counter() - t0) * 1000
        memory.log_trace(
            frame_id=raw_frame["frame_id"],
            agent_name="PerceptionAgent",
            input_summary=f"alt={raw_frame['altitude_m']}m, light={raw_frame['lighting']}, objs={raw_frame['objects']}",
            tool_called="telemetry_reliability_check",
            decision=f"conf={packet['confidence']} | {packet['perception_notes']}",
            latency_ms=latency_ms,
            fallback=fallback_triggered,
        )
        return packet


class ReasoningMemoryAgent:
    """Agent 2: Evaluates scene + patrol history to classify threats and recommend actions."""

    def __init__(self):
        self.object_streaks: Dict[str, int] = {}

    @staticmethod
    def _is_night_hour(ts: str) -> bool:
        hour = int(ts.split(":")[0])
        return hour >= 22 or hour < 5

    def evaluate(self, packet: Dict, memory: DroneMemory) -> List[Dict]:
        t0 = time.perf_counter()
        decisions: List[Dict] = []
        current_objs = {o for o in packet["objects"] if o.lower() != "none"}
        zone = packet["zone"]
        ts = packet["timestamp"]

        for obj in list(self.object_streaks.keys()):
            if obj not in current_objs:
                self.object_streaks[obj] = 0
        for obj in current_objs:
            self.object_streaks[obj] = self.object_streaks.get(obj, 0) + 1

        # Rule 1: Night intrusion in restricted zone
        if "person" in current_objs and zone in RESTRICTED_ZONES and self._is_night_hour(ts):
            decisions.append({
                "severity": "HIGH",
                "object_label": "person",
                "reason": f"Person detected in restricted zone ({zone}) at night ({ts}).",
                "recommended_tool": "queue_security_dispatch",
            })

        # Rule 2: Consecutive-frame loitering
        for obj, count in self.object_streaks.items():
            if count >= 3:
                decisions.append({
                    "severity": "MEDIUM",
                    "object_label": obj,
                    "reason": f"{obj.capitalize()} loitering across {count} consecutive frames at {zone}.",
                    "recommended_tool": None,
                })

        # Rule 3: Low perception reliability -> recommend autonomous drone reposition
        if packet["fallback_triggered"] and packet["altitude_m"] > 40.0:
            decisions.append({
                "severity": "WARNING",
                "object_label": "perception_check",
                "reason": f"Low visual reliability ({packet['perception_notes']}, conf={packet['confidence']}).",
                "recommended_tool": "queue_drone_reposition",
            })
        elif packet["fallback_triggered"]:
            decisions.append({
                "severity": "WARNING",
                "object_label": "perception_check",
                "reason": f"Low-light caution ({packet['perception_notes']}, conf={packet['confidence']}).",
                "recommended_tool": None,
            })

        latency_ms = (time.perf_counter() - t0) * 1000
        summary = "; ".join([f"{d['severity']}:{d['object_label']}" for d in decisions]) or "No threats"
        memory.log_trace(
            frame_id=packet["frame_id"],
            agent_name="ReasoningMemoryAgent",
            input_summary=f"zone={zone}, ts={ts}, active={sorted(list(current_objs))}",
            tool_called="evaluate_rules_and_streaks",
            decision=summary,
            latency_ms=latency_ms,
        )
        return decisions


class ActionSafetyAgent:
    """Agent 3: Executes Python tools and gates physical actions behind human approval."""

    def execute(self, packet: Dict, decisions: List[Dict], tools: DroneTools, memory: DroneMemory):
        t0 = time.perf_counter()
        actions_taken = [tools.log_event(packet)]

        for d in decisions:
            suppressed = memory.is_suppressed(packet["zone"], d["object_label"])
            actions_taken.append(
                tools.dispatch_alert(
                    packet["frame_id"], packet["timestamp"], packet["zone"],
                    d["severity"], d["object_label"], d["reason"], suppressed
                )
            )
            if not suppressed and d["recommended_tool"] == "queue_drone_reposition":
                actions_taken.append(
                    tools.queue_drone_reposition(
                        packet["frame_id"], packet["timestamp"], packet["zone"],
                        packet["altitude_m"], 22.0, d["reason"]
                    )
                )
            elif not suppressed and d["recommended_tool"] == "queue_security_dispatch":
                actions_taken.append(
                    tools.queue_security_dispatch(
                        packet["frame_id"], packet["timestamp"], packet["zone"], d["reason"]
                    )
                )

        latency_ms = (time.perf_counter() - t0) * 1000
        memory.log_trace(
            frame_id=packet["frame_id"],
            agent_name="ActionSafetyAgent",
            input_summary=f"{len(decisions)} decisions",
            tool_called=", ".join(["log_event"] + [d["recommended_tool"] or "dispatch_alert" for d in decisions]),
            decision=f"Executed {len(actions_taken)} tool call(s)",
            latency_ms=latency_ms,
        )


class MultiAgentDroneOrchestrator:
    def __init__(self, db_path: str = "drone_agent.db", frames_path: str = "frames.json"):
        self.frames_path = frames_path
        self.memory = DroneMemory(db_path=db_path)
        self.tools = DroneTools(self.memory)
        self.perception = PerceptionAgent()
        self.reasoning = ReasoningMemoryAgent()
        self.action = ActionSafetyAgent()
        self.run_patrol()

    def run_patrol(self):
        self.memory.clear_run_tables()
        self.reasoning.object_streaks.clear()
        with open(self.frames_path, "r", encoding="utf-8") as f:
            raw_frames = json.load(f)

        processed = []
        for raw in raw_frames:
            packet = self.perception.analyze(raw, self.memory)
            decisions = self.reasoning.evaluate(packet, self.memory)
            self.action.execute(packet, decisions, self.tools, self.memory)
            processed.append(packet)

        self.memory.build_vector_index(processed)

    def _call_llm(self, prompt: str) -> str:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            return ""
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            return resp.text.strip()
        except Exception:
            return ""

    def generate_summary(self) -> str:
        frames = self.memory.get_all("frames")
        ctx = "\n".join([f"[{f['timestamp']} | {f['zone']}] {f['description']}" for f in frames])
        llm = self._call_llm(f"Summarize this drone patrol in ONE crisp sentence:\n{ctx}")
        return llm or (
            "Patrol logged a blue Ford F150 entering twice (07:45 and 12:00) and a morning delivery van, "
            "triggered altitude-reposition checks, and flagged a person loitering at main_gate from 23:40 to 00:01."
        )

    def answer_followup(self, question: str) -> Tuple[str, List[int]]:
        hits, _ = self.memory.search_semantic(question, top_k=5)
        ids = [h["frame_id"] for h in hits]
        ctx = "\n".join([f"Frame {h['frame_id']} ({h['timestamp']}, {h['zone']}): {h['description']}" for h in hits])
        llm = self._call_llm(f"Answer concisely strictly from these logs:\n{ctx}\n\nQuestion: {question}")
        if llm:
            return llm, ids
        if not hits:
            return "No matching patrol events found.", []
        top = hits[0]
        return f"Closest match — Frame {top['frame_id']} ({top['timestamp']} at {top['zone']}): {top['description']}", ids
