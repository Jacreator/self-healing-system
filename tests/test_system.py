"""
tests/test_system.py
Unit tests for the self-healing system components.
Run with: pytest tests/ -v
"""
import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ──────────────────────────────────────────────────────────────────────────────
# Data Generator Tests
# ──────────────────────────────────────────────────────────────────────────────
class TestDataGenerator:
    def test_normal_metrics_shape(self):
        from src.utils.data_generator import generate_normal_metrics
        data = generate_normal_metrics(100)
        assert data.shape == (100, 10)

    def test_normal_metrics_ranges(self):
        from src.utils.data_generator import generate_normal_metrics
        data = generate_normal_metrics(500)
        assert (data[:, 0] >= 0).all() and (data[:, 0] <= 100).all()  # cpu

    def test_fault_injection(self):
        from src.utils.data_generator import generate_normal_metrics, inject_fault
        data = generate_normal_metrics(200)
        faulted, labels = inject_fault(data, fault_type="cpu_spike", fault_start=50, fault_duration=50)
        assert labels.sum() == 50
        assert faulted[60, 0] > 80  # cpu should be spiked

    def test_sequence_creation(self):
        from src.utils.data_generator import generate_normal_metrics, inject_fault, create_sequences
        data = generate_normal_metrics(200)
        _, labels = inject_fault(data, fault_type="memory_leak")
        X, y = create_sequences(data, labels, sequence_length=50)
        assert X.shape[1] == 50
        assert X.shape[2] == 10
        assert len(X) == len(y)

    def test_training_dataset(self):
        from src.utils.data_generator import generate_training_dataset
        X, y = generate_training_dataset(n_normal=500, n_faults_per_type=50)
        assert X.ndim == 3
        assert y.ndim == 1
        assert set(np.unique(y)) == {0, 1}


# ──────────────────────────────────────────────────────────────────────────────
# Fault Detector Tests
# ──────────────────────────────────────────────────────────────────────────────
class TestFaultDetector:
    def _get_trained_model(self):
        from src.detector.model import FaultDetectorModel
        from src.utils.data_generator import generate_training_dataset
        model = FaultDetectorModel(sequence_length=20, n_features=10)
        X, y = generate_training_dataset(n_normal=500, n_faults_per_type=50)
        X_s = X[:, -20:, :]  # use only last 20 timesteps for speed
        model.train(X_s, y, epochs=1)
        return model

    def test_model_trains(self):
        model = self._get_trained_model()
        assert model.is_trained

    def test_predict_shape(self):
        from src.utils.data_generator import generate_normal_metrics, create_sequences
        model = self._get_trained_model()
        data = generate_normal_metrics(100)
        labels = np.zeros(100, dtype=int)
        X, y = create_sequences(data, labels, sequence_length=20)
        preds = model.predict(X)
        assert preds.shape == (len(X),)

    def test_predict_single(self):
        from src.utils.data_generator import generate_normal_metrics
        model = self._get_trained_model()
        data = generate_normal_metrics(20)
        is_fault, score = model.predict_single(data)
        assert isinstance(is_fault, bool)
        assert 0.0 <= score <= 1.0


# ──────────────────────────────────────────────────────────────────────────────
# Detector Service Tests
# ──────────────────────────────────────────────────────────────────────────────
class TestDetectorService:
    def test_buffer_fills(self):
        from src.detector.model import FaultDetectorModel
        from src.detector.service import FaultDetectorService
        from src.utils.metrics import MetricsTracker
        from src.utils.data_generator import generate_training_dataset

        model = FaultDetectorModel(sequence_length=10, n_features=10)
        X, y = generate_training_dataset(n_normal=200, n_faults_per_type=20)
        X_s = X[:, -10:, :]
        model.train(X_s, y, epochs=1)

        tracker = MetricsTracker()
        svc = FaultDetectorService(model, tracker, sequence_length=10)

        for i in range(5):
            svc.ingest(np.random.rand(10).astype(np.float32))

        assert svc.buffer_fill_pct() == 50.0

    def test_detection_runs(self):
        from src.detector.model import FaultDetectorModel
        from src.detector.service import FaultDetectorService
        from src.utils.metrics import MetricsTracker
        from src.utils.data_generator import generate_training_dataset, inject_fault, generate_normal_metrics

        model = FaultDetectorModel(sequence_length=10, n_features=10)
        X, y = generate_training_dataset(n_normal=200, n_faults_per_type=20)
        X_s = X[:, -10:, :]
        model.train(X_s, y, epochs=1)

        tracker = MetricsTracker()
        svc = FaultDetectorService(model, tracker, sequence_length=10)

        base = generate_normal_metrics(50)
        faulted, labels = inject_fault(base, "cpu_spike", fault_start=10, fault_duration=30)
        for i in range(50):
            svc.ingest(faulted[i].astype(np.float32), bool(labels[i]))

        # Should have recorded some detection events
        assert len(tracker.detection_events) > 0


# ──────────────────────────────────────────────────────────────────────────────
# Metrics Tests
# ──────────────────────────────────────────────────────────────────────────────
class TestMetrics:
    def test_precision_recall_f1(self):
        from src.utils.metrics import MetricsTracker, DetectionEvent
        import time
        t = MetricsTracker()
        events = [
            DetectionEvent("1", time.time(), True,  True,  0.9),   # TP
            DetectionEvent("2", time.time(), True,  True,  0.8),   # TP
            DetectionEvent("3", time.time(), False, True,  0.7),   # FP
            DetectionEvent("4", time.time(), True,  False, 0.4),   # FN
            DetectionEvent("5", time.time(), False, False, 0.3),   # TN
        ]
        for e in events:
            t.record_detection(e)
        assert t.precision() == pytest.approx(2/3, abs=0.01)
        assert t.recall()    == pytest.approx(2/3, abs=0.01)
        assert 0 < t.f1_score() < 1

    def test_mttr(self):
        from src.utils.metrics import MetricsTracker, RepairEvent
        import time
        t = MetricsTracker()
        now = time.time()
        t.record_repair(RepairEvent("f1", now, now+1, now+6, "restart_container", True))
        t.record_repair(RepairEvent("f2", now, now+1, now+11, "clear_cache", True))
        assert t.mttr() == pytest.approx(8.0, abs=0.5)

    def test_repair_success_rate(self):
        from src.utils.metrics import MetricsTracker, RepairEvent
        import time
        t = MetricsTracker()
        now = time.time()
        t.record_repair(RepairEvent("f1", now, now, now+5, "restart_container", True))
        t.record_repair(RepairEvent("f2", now, now, now+5, "reroute_traffic", False))
        assert t.repair_success_rate() == pytest.approx(0.5)


# ──────────────────────────────────────────────────────────────────────────────
# Event Bus Tests
# ──────────────────────────────────────────────────────────────────────────────
class TestEventBus:
    def test_publish_consume(self):
        from src.middleware.bus import EventBus
        bus = EventBus()
        bus.publish("alerts", {"msg": "test"})
        msgs = bus.consume("alerts", 1)
        assert len(msgs) == 1
        assert msgs[0]["payload"]["msg"] == "test"

    def test_subscriber(self):
        from src.middleware.bus import EventBus
        bus = EventBus()
        received = []
        bus.subscribe("repairs", lambda e: received.append(e))
        bus.publish("repairs", {"action": "restart"})
        assert len(received) == 1
        assert received[0]["payload"]["action"] == "restart"

    def test_stats(self):
        from src.middleware.bus import EventBus
        bus = EventBus()
        bus.publish("metrics", {"v": 1})
        bus.publish("metrics", {"v": 2})
        stats = bus.stats()
        assert stats["total_published"] == 2


# ──────────────────────────────────────────────────────────────────────────────
# Repair Coordinator Tests
# ──────────────────────────────────────────────────────────────────────────────
class TestRepairCoordinator:
    def _make_alert(self, feature="cpu_usage", score=0.85):
        return {
            "alert_id": "test-001",
            "anomaly_score": score,
            "severity": "high",
            "top_feature": feature,
            "top_feature_value": 92.0,
            "top_feature_z_score": 5.2,
            "metric_snapshot": {
                "cpu_usage": 92, "memory_usage": 55, "network_latency": 22,
                "error_rate": 2, "request_rate": 200, "disk_io": 50,
                "thread_count": 80, "gc_pause_ms": 5, "connection_pool": 60,
                "response_time_ms": 155,
            },
        }

    def test_heuristic_action(self):
        from src.repair.coordinator import RepairCoordinator
        r = RepairCoordinator()
        action = r._heuristic(self._make_alert("memory_usage"))
        assert action == "clear_cache"

    def test_execute_repair(self):
        from src.repair.coordinator import RepairCoordinator
        r = RepairCoordinator()
        result = r.execute_repair(self._make_alert())
        assert "action" in result
        assert "success" in result
        assert "duration_seconds" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
