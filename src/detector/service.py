"""
detector/service.py
Real-time fault detection service.
Maintains a rolling window of system metrics and triggers alerts.
"""
import time
import uuid
import asyncio
import numpy as np
from collections import deque
from typing import Callable, Optional, List

from .model import FaultDetectorModel
from ..utils.metrics import MetricsTracker, DetectionEvent
from ..utils.data_generator import FEATURE_NAMES


class FaultDetectorService:
    """
    Wraps the CNN-LSTM model in a streaming detection loop.
    Ingests raw metric vectors and emits fault alerts.
    """

    def __init__(
        self,
        model: FaultDetectorModel,
        metrics_tracker: MetricsTracker,
        sequence_length: int = 50,
        on_fault: Optional[Callable] = None,
    ):
        self.model = model
        self.metrics_tracker = metrics_tracker
        self.sequence_length = sequence_length
        self.on_fault = on_fault  # callback when fault detected

        # Rolling buffer of metric vectors
        self._buffer: deque = deque(maxlen=sequence_length)
        self._running = False
        self._alert_history: List[dict] = []

    # ──────────────────────────────────────────
    # Ingest
    # ──────────────────────────────────────────
    def ingest(self, metric_vector: np.ndarray, ground_truth: bool = False) -> Optional[dict]:
        """
        Push a single metric vector into the buffer.
        Returns an alert dict if a fault is detected, otherwise None.

        metric_vector: shape (n_features,)
        """
        self._buffer.append(metric_vector)

        if len(self._buffer) < self.sequence_length:
            return None  # not enough data yet

        sequence = np.array(self._buffer)  # (seq_len, n_features)

        if not self.model.is_trained:
            return None

        is_fault, score = self.model.predict_single(sequence)

        # Record detection event
        fault_id = str(uuid.uuid4())[:8]
        event = DetectionEvent(
            fault_id=fault_id,
            detected_at=time.time(),
            actual_fault=ground_truth,
            predicted_fault=is_fault,
            anomaly_score=score,
        )
        self.metrics_tracker.record_detection(event)

        if is_fault:
            alert = self._build_alert(fault_id, score, metric_vector)
            self._alert_history.append(alert)

            if self.on_fault:
                self.on_fault(alert)

            return alert

        return None

    def _build_alert(self, fault_id: str, score: float, latest: np.ndarray) -> dict:
        """Construct a structured alert payload."""
        # Identify the most anomalous feature
        mean_normal = np.array([40, 55, 20, 2, 200, 50, 80, 5, 60, 150], dtype=float)
        std_normal   = np.array([10,  8,  5, 1,  30, 10, 15, 3, 10,  30], dtype=float)
        z_scores = np.abs((latest - mean_normal) / (std_normal + 1e-9))
        top_feature_idx = int(np.argmax(z_scores))

        return {
            "alert_id": fault_id,
            "timestamp": time.time(),
            "anomaly_score": round(score, 4),
            "severity": self._severity(score),
            "top_feature": FEATURE_NAMES[top_feature_idx] if top_feature_idx < len(FEATURE_NAMES) else "unknown",
            "top_feature_value": float(latest[top_feature_idx]),
            "top_feature_z_score": round(float(z_scores[top_feature_idx]), 2),
            "metric_snapshot": {
                FEATURE_NAMES[i]: round(float(latest[i]), 2)
                for i in range(min(len(latest), len(FEATURE_NAMES)))
            },
            "status": "open",
        }

    @staticmethod
    def _severity(score: float) -> str:
        if score >= 0.90:
            return "critical"
        elif score >= 0.80:
            return "high"
        elif score >= 0.65:
            return "medium"
        return "low"

    # ──────────────────────────────────────────
    # Async streaming loop (simulation)
    # ──────────────────────────────────────────
    async def run_simulation(
        self,
        metric_stream,
        interval_seconds: float = 1.0,
        max_steps: int = None,
    ):
        """
        Run detection over an async metric stream.
        metric_stream: async generator yielding (np.ndarray, bool)
        """
        self._running = True
        step = 0
        async for vector, ground_truth in metric_stream:
            if not self._running:
                break
            self.ingest(vector, ground_truth)
            await asyncio.sleep(interval_seconds)
            step += 1
            if max_steps and step >= max_steps:
                break

    def stop(self):
        self._running = False

    # ──────────────────────────────────────────
    # State
    # ──────────────────────────────────────────
    def get_recent_alerts(self, n: int = 10) -> List[dict]:
        return self._alert_history[-n:]

    def buffer_fill_pct(self) -> float:
        return len(self._buffer) / self.sequence_length * 100

    def clear_buffer(self):
        self._buffer.clear()
