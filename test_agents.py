import pytest
from agents import MultiAgentDroneOrchestrator, PerceptionAgent, ReasoningMemoryAgent
from memory import DroneMemory


@pytest.fixture
def orch(tmp_path):
    db_file = str(tmp_path / "test_drone.db")
    return MultiAgentDroneOrchestrator(db_path=db_file, frames_path="frames.json")


def test_pipeline_indexes_all_frames_and_logs_traces(orch):
    frames = orch.memory.get_all("frames")
    traces = orch.memory.get_all("agent_traces")
    assert len(frames) > 0
    # 3 agents (Perception, Reasoning, Action) should log a trace per frame
    assert len(traces) == len(frames) * 3


def test_perception_fallback_on_high_altitude(tmp_path):
    memory = DroneMemory(db_path=str(tmp_path / "test_perc.db"))
    agent = PerceptionAgent()
    high_alt_frame = {
        "frame_id": 99,
        "timestamp": "14:00",
        "zone": "perimeter_north",
        "altitude_m": 46.5,
        "lighting": "day",
        "objects": ["person"],
        "description": "Distant person walking near fence",
    }
    packet = agent.analyze(high_alt_frame, memory)
    assert packet["fallback_triggered"] is True
    assert packet["confidence"] < 0.8


def test_reasoning_flags_night_intrusion(tmp_path):
    memory = DroneMemory(db_path=str(tmp_path / "test_reason.db"))
    agent = ReasoningMemoryAgent()
    packet = {
        "frame_id": 100,
        "timestamp": "23:45",
        "zone": "main_gate",
        "altitude_m": 20.0,
        "lighting": "low",
        "objects": ["person"],
        "description": "Person standing at main gate",
        "confidence": 0.79,
        "fallback_triggered": True,
        "perception_notes": "low-light active object",
    }
    decisions = agent.evaluate(packet, memory)
    high = [d for d in decisions if d["severity"] == "HIGH"]
    assert len(high) == 1
    assert high[0]["recommended_tool"] == "queue_security_dispatch"


def test_hitl_approval_gate(orch):
    actions = orch.memory.get_all("pending_actions")
    assert len(actions) > 0
    first_id = actions[0]["action_id"]
    assert actions[0]["status"] == "PENDING_APPROVAL"

    orch.memory.resolve_action(first_id, "APPROVED")
    updated = [a for a in orch.memory.get_all("pending_actions") if a["action_id"] == first_id][0]
    assert updated["status"] == "APPROVED"


def test_false_positive_suppression_persists(orch):
    alerts = [a for a in orch.memory.get_all("alerts") if a["severity"] != "WARNING"]
    assert len(alerts) > 0
    target = alerts[0]

    orch.memory.mark_false_positive(target["zone"], target["object_label"])
    assert orch.memory.is_suppressed(target["zone"], target["object_label"]) is True


def test_semantic_search_outperforms_keyword(orch):
    sem_hits, sem_ms = orch.memory.search_semantic("blue truck", top_k=3)
    kw_hits, _ = orch.memory.search_keyword("blue truck")
    assert len(sem_hits) > 0
    assert sem_ms >= 0.0
    # Semantic search should retrieve the Ford F150 even if exact phrase "blue truck" isn't present
    assert len(sem_hits) >= len(kw_hits)
