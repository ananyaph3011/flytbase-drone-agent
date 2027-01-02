from typing import Dict
from memory import DroneMemory


class DroneTools:
    """Concrete Python tools that the Action & Safety Agent executes."""

    def __init__(self, memory: DroneMemory):
        self.memory = memory

    def log_event(self, frame_packet: Dict) -> str:
        self.memory.save_frame(frame_packet)
        return f"Logged Frame {frame_packet['frame_id']} ({frame_packet['zone']})"

    def dispatch_alert(self, frame_id: int, timestamp: str, zone: str,
                       severity: str, object_label: str, reason: str, suppressed: bool) -> str:
        self.memory.save_alert(frame_id, timestamp, zone, severity, object_label, reason, suppressed)
        return f"Dispatched {severity} alert for {object_label} at {zone}"

    def queue_drone_reposition(self, frame_id: int, timestamp: str, zone: str,
                               current_alt_m: float, target_alt_m: float, reason: str) -> str:
        params = {"current_alt_m": current_alt_m, "target_alt_m": target_alt_m}
        self.memory.save_pending_action(
            frame_id, timestamp, zone, "REPOSITION_DRONE_ALTITUDE", params, reason
        )
        return f"Queued HITL action: lower altitude {current_alt_m}m -> {target_alt_m}m at {zone}"

    def queue_security_dispatch(self, frame_id: int, timestamp: str, zone: str, reason: str) -> str:
        params = {"dispatch_unit": "On-site Security Guard", "priority": "IMMEDIATE"}
        self.memory.save_pending_action(
            frame_id, timestamp, zone, "DISPATCH_SECURITY_RESPONSE", params, reason
        )
        return f"Queued HITL action: dispatch security guard to {zone}"
