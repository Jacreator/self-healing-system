"""
utils/metrics.py
Tracks research metrics: Precision, Recall, F1, MTTD, MTTR, Resource Overhead
"""
import time
import json
from dataclasses import dataclass, field, asdict
from typing import List, Optional
from pathlib import Path


@dataclass
class DetectionEvent:
    fault_id: str
    detected_at: float         # unix timestamp
    actual_fault: bool         # ground truth
    predicted_fault: bool      # model prediction
    anomaly_score: float
    fault_type: str = "unknown"


@dataclass
class RepairEvent:
    fault_id: str
    fault_detected_at: float
    repair_started_at: float
    repair_completed_at: float
    action_taken: str
    success: bool
    resource_cpu_before: float = 0.0
    resource_cpu_after: float = 0.0
    resource_mem_before: float = 0.0
    resource_mem_after: float = 0.0


class MetricsTracker:
    """Accumulates detection and repair events, computes research metrics."""

    def __init__(self, audit_log_path: str = "logs/audit.jsonl"):
        self.detection_events: List[DetectionEvent] = []
        self.repair_events: List[RepairEvent] = []
        self.audit_log_path = Path(audit_log_path)
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._start_time = time.time()

    # ──────────────────────────────────────────
    # Recording
    # ──────────────────────────────────────────
    def record_detection(self, event: DetectionEvent):
        self.detection_events.append(event)
        self._append_audit("detection", asdict(event))

    def record_repair(self, event: RepairEvent):
        self.repair_events.append(event)
        self._append_audit("repair", asdict(event))

    def _append_audit(self, event_type: str, data: dict):
        record = {"event_type": event_type, "timestamp": time.time(), **data}
        with open(self.audit_log_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    # ──────────────────────────────────────────
    # Detection Metrics
    # ──────────────────────────────────────────
    def precision(self) -> float:
        tp = sum(1 for e in self.detection_events if e.predicted_fault and e.actual_fault)
        fp = sum(1 for e in self.detection_events if e.predicted_fault and not e.actual_fault)
        return tp / (tp + fp) if (tp + fp) > 0 else 0.0

    def recall(self) -> float:
        tp = sum(1 for e in self.detection_events if e.predicted_fault and e.actual_fault)
        fn = sum(1 for e in self.detection_events if not e.predicted_fault and e.actual_fault)
        return tp / (tp + fn) if (tp + fn) > 0 else 0.0

    def f1_score(self) -> float:
        p, r = self.precision(), self.recall()
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    def mttd(self) -> float:
        """Mean Time to Detection (seconds from fault injection to detection)."""
        # Simplified: average time per detection event relative to start
        if not self.detection_events:
            return 0.0
        times = [e.detected_at - self._start_time for e in self.detection_events if e.predicted_fault]
        return sum(times) / len(times) if times else 0.0

    # ──────────────────────────────────────────
    # Repair Metrics
    # ──────────────────────────────────────────
    def mttr(self) -> float:
        """Mean Time to Recovery (seconds from fault detection to repair completion)."""
        times = [
            e.repair_completed_at - e.fault_detected_at
            for e in self.repair_events
        ]
        return sum(times) / len(times) if times else 0.0

    def repair_success_rate(self) -> float:
        if not self.repair_events:
            return 0.0
        return sum(1 for e in self.repair_events if e.success) / len(self.repair_events)

    def resource_overhead(self) -> dict:
        """Average CPU and memory overhead during repair."""
        if not self.repair_events:
            return {"cpu_delta_pct": 0.0, "mem_delta_pct": 0.0}
        cpu_deltas = [
            (e.resource_cpu_after - e.resource_cpu_before) / max(e.resource_cpu_before, 0.001) * 100
            for e in self.repair_events
        ]
        mem_deltas = [
            (e.resource_mem_after - e.resource_mem_before) / max(e.resource_mem_before, 0.001) * 100
            for e in self.repair_events
        ]
        return {
            "cpu_delta_pct": sum(cpu_deltas) / len(cpu_deltas),
            "mem_delta_pct": sum(mem_deltas) / len(mem_deltas),
        }

    # ──────────────────────────────────────────
    # Summary
    # ──────────────────────────────────────────
    def summary(self) -> dict:
        return {
            "detection": {
                "total_events": len(self.detection_events),
                "precision": round(self.precision(), 4),
                "recall": round(self.recall(), 4),
                "f1_score": round(self.f1_score(), 4),
                "mttd_seconds": round(self.mttd(), 2),
            },
            "repair": {
                "total_repairs": len(self.repair_events),
                "mttr_seconds": round(self.mttr(), 2),
                "repair_success_rate": round(self.repair_success_rate(), 4),
                "resource_overhead": self.resource_overhead(),
            },
        }
