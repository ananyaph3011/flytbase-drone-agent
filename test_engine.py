"""6 pytest unit tests for the Drone Security Analyst Agent backend."""

from __future__ import annotations

from pathlib import Path

from engine import DroneSecurityEngine, evaluate_perception

FRAMES_FILE = Path(__file__).resolve().parent / "frames.json"


def _make_engine(tmp_path: Path) -> DroneSecurityEngine:
    db_file = tmp_path / "test_drone_agent.db"
    return DroneSecurityEngine(db_path=db_file, frames_path=FRAMES_FILE, auto_ingest=True)


def test_blue_ford_f150_logged_across_multiple_timestamps(tmp_path: Path) -> None:
    """Blue Ford F150 is logged in SQLite across morning and noon timestamps."""
    engine = _make_engine(tmp_path)
    try:
        matches = engine.logger.get_frames_by_object("blue Ford F150")
        assert len(matches) >= 2
        timestamps = [m["timestamp"] for m in matches]
        assert len(set(timestamps)) >= 2
        assert "08:12" in timestamps
        assert "12:00" in timestamps
    finally:
        engine.logger.close()


def test_high_alert_person_main_gate_midnight(tmp_path: Path) -> None:
    """HIGH alert is raised for a person at main_gate at midnight (00:01)."""
    engine = _make_engine(tmp_path)
    try:
        high_alerts = engine.logger.get_alerts(severity="HIGH", status="active")
        midnight_hits = [
            a
            for a in high_alerts
            if a["zone"] == "main_gate"
            and a["object_label"].lower() == "person"
            and a["timestamp"] == "00:01"
        ]
        assert len(midnight_hits) == 1
        assert midnight_hits[0]["rule_name"] == "night_restricted_person"
    finally:
        engine.logger.close()


def test_medium_loitering_alert_for_three_plus_consecutive_frames(tmp_path: Path) -> None:
    """MEDIUM loitering alert is triggered when person appears in 3+ consecutive frames."""
    engine = _make_engine(tmp_path)
    try:
        med_alerts = engine.logger.get_alerts(severity="MEDIUM", status="active")
        loitering = [
            a
            for a in med_alerts
            if a["object_label"].lower() == "person"
            and a["zone"] == "main_gate"
            and a["rule_name"] == "loitering_consecutive_frames"
        ]
        assert len(loitering) >= 1
        assert "consecutive frames" in loitering[0]["message"]
    finally:
        engine.logger.close()


def test_perception_warning_triggered_above_40m(tmp_path: Path) -> None:
    """Perception reliability warning triggers when altitude_m > 40."""
    check = evaluate_perception(
        {"altitude_m": 45.5, "lighting": "day"}
    )
    assert check["perception_warning"] is True
    assert check["confidence"] < 0.95
    assert any("high_altitude" in r for r in check["perception_reasons"])

    engine = _make_engine(tmp_path)
    try:
        warnings = engine.logger.get_alerts(severity="WARNING")
        high_alt_warnings = [w for w in warnings if w["altitude_m"] > 40.0]
        assert len(high_alt_warnings) >= 2
    finally:
        engine.logger.close()


def test_forensic_search_relevant_and_fast(tmp_path: Path) -> None:
    """Forensic search returns relevant frames in under 500ms."""
    engine = _make_engine(tmp_path)
    try:
        res = engine.search_frames("blue truck", top_k=5)
        assert res["latency_ms"] < 500.0
        assert len(res["results"]) > 0
        top_frame = res["results"][0]
        assert any("ford f150" in obj.lower() for obj in top_frame["objects"])

        res_midnight = engine.search_frames("person at midnight", top_k=5)
        assert res_midnight["latency_ms"] < 500.0
        top_ids = [r["frame_id"] for r in res_midnight["results"][:3]]
        assert 1 in top_ids
    finally:
        engine.logger.close()


def test_false_positive_feedback_suppresses_duplicate_alerts(tmp_path: Path) -> None:
    """False-positive feedback persists in SQLite and suppresses duplicate alerts."""
    engine = _make_engine(tmp_path)
    try:
        high_alerts = engine.logger.get_alerts(severity="HIGH", status="active")
        target = next(a for a in high_alerts if a["zone"] == "main_gate")

        fb = engine.mark_false_positive(target["alert_id"])
        assert fb is not None
        assert fb["zone"] == "main_gate"
        assert fb["object_label"].lower() == "person"
        assert engine.logger.is_suppressed("main_gate", "person") is True

        # Existing matching HIGH/MEDIUM alerts should be marked false_positive
        remaining_active_high = [
            a
            for a in engine.logger.get_alerts(severity="HIGH", status="active")
            if a["zone"] == "main_gate" and a["object_label"].lower() == "person"
        ]
        assert len(remaining_active_high) == 0

        # Clearing alerts and re-processing frames must NOT re-create suppressed alerts
        engine.load_and_process_frames(reset_alerts=True)
        regenerated_high = [
            a
            for a in engine.logger.get_alerts(severity="HIGH", status="active")
            if a["zone"] == "main_gate" and a["object_label"].lower() == "person"
        ]
        regenerated_med = [
            a
            for a in engine.logger.get_alerts(severity="MEDIUM", status="active")
            if a["zone"] == "main_gate" and a["object_label"].lower() == "person"
        ]
        assert len(regenerated_high) == 0
        assert len(regenerated_med) == 0

        feedback_rows = engine.logger.get_false_positive_feedback()
        assert len(feedback_rows) == 1
    finally:
        engine.logger.close()
