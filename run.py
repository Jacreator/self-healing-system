"""
run.py
Single entry point for the Autonomous Self-Healing System.
Usage:
    python run.py                    # Start the API server (default)
    python run.py --train            # Train detector + RL agent
    python run.py --simulate         # Run a quick demo simulation
    python run.py --metrics          # Print current metrics
"""
import sys
import argparse
import os
import numpy as np

# Ensure src is on the path
sys.path.insert(0, os.path.dirname(__file__))


def start_api():
    import uvicorn
    print("\n" + "="*60)
    print("  Autonomous Self-Healing System — API Server")
    print("="*60)
    print("  Docs:    http://localhost:8000/docs")
    print("  Health:  http://localhost:8000/health")
    print("  Metrics: http://localhost:8000/metrics")
    print("="*60 + "\n")
    uvicorn.run(
        "src.dashboard.api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )


class _Tee:
    """Write everything to both the screen and a log file."""

    def __init__(self, *streams):
        self._streams = streams

    def close(self):
        # Leave the real screen streams open; the log file is closed in train_models()
        self.flush()

    def fileno(self):
        return self._streams[0].fileno()
    
    def write(self, data):
        for s in self._streams:
            s.write(data)
        return len(data)

    def flush(self):
        for s in self._streams:
            s.flush()

    def isatty(self):
        return False


def train_models():
    from datetime import datetime
    os.makedirs("logs", exist_ok=True)
    log_path = os.path.join("logs", f"training_{datetime.now():%Y%m%d_%H%M%S}.log")
    log_file = open(log_path, "w", encoding="utf-8")
    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout = _Tee(old_stdout, log_file)
    sys.stderr = _Tee(old_stderr, log_file)
    try:
        _train_models()
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
        log_file.close()
        print(f"[Train] Training log saved to {log_path}")


def _train_models():
    print("\n[Train] Starting model training pipeline...\n")

    # 1. Generate data
    from src.utils.data_generator import generate_training_dataset
    print("[Train] Generating synthetic training data...")
    X, y = generate_training_dataset(n_normal=5000, n_faults_per_type=500)
    split = int(len(X) * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    print(f"[Train] Dataset: {len(X_train)} train / {len(X_val)} val samples")

    # 2. Train detector
    from src.detector.model import FaultDetectorModel
    os.makedirs("models", exist_ok=True)
    detector = FaultDetectorModel()
    detector.build()
    history = detector.train(X_train, y_train, X_val, y_val, epochs=15)
    detector.save()
    print(f"[Train] Detector trained. Final val accuracy: {history.get('val_accuracy', ['?'])[-1]}")

    if "val_loss" in history:
        import json
        val_loss = history["val_loss"]
        best_idx = min(range(len(val_loss)), key=lambda i: val_loss[i])
        summary = {
            "epochs_run": len(val_loss),
            "best_epoch": best_idx + 1,
            "best_val_loss": float(val_loss[best_idx]),
        }
        os.makedirs("results", exist_ok=True)
        with open(os.path.join("results", "training_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[Train] Best epoch: {summary['best_epoch']} "
            f"(val_loss={summary['best_val_loss']:.4f}) of {summary['epochs_run']}")

    # 3. Fit explainability
    from src.explainability.engine import ExplainabilityEngine
    xai = ExplainabilityEngine()
    xai.fit(X_train[:, -1, :])
    print("[Train] Explainability engine fitted.")

    # 4. Train RL agent
    from src.repair.coordinator import RepairCoordinator
    coordinator = RepairCoordinator(model_dir="models")
    coordinator.train(total_timesteps=20_000)
    print("[Train] All models trained successfully.")


def run_simulation():
    print("\n[Simulate] Running fault injection demo...\n")
    from src.detector.model import FaultDetectorModel
    from src.detector.service import FaultDetectorService
    from src.repair.coordinator import RepairCoordinator
    from src.explainability.engine import ExplainabilityEngine
    from src.middleware.bus import EventBus, OODAOrchestrator
    from src.utils.metrics import MetricsTracker
    from src.utils.data_generator import (
        generate_normal_metrics, inject_fault, generate_training_dataset, FAULT_TYPES
    )

    # Init
    tracker = MetricsTracker()
    model = FaultDetectorModel(sequence_length=50, n_features=10)
    if not model.load():
        print("[Simulate] Training quick detector...")
        X, y = generate_training_dataset(n_normal=2000, n_faults_per_type=200)
        model.train(X, y, epochs=3)

    detector = FaultDetectorService(model, tracker)
    repair = RepairCoordinator()
    xai = ExplainabilityEngine()
    X, _ = generate_training_dataset(n_normal=300, n_faults_per_type=30)
    xai.fit(X[:, -1, :])

    bus = EventBus()
    ooda = OODAOrchestrator(bus, detector, repair, xai)

    # Simulate
    fault_type = "cpu_spike"
    n_steps = 150
    fault_start = 60
    print(f"[Simulate] Injecting '{fault_type}' fault at step {fault_start}/{n_steps}")

    base = generate_normal_metrics(n_steps)
    data, labels = inject_fault(base, fault_type=fault_type, fault_start=fault_start, fault_duration=60)

    alerts_seen = 0
    for i in range(n_steps):
        vector = data[i].astype(np.float32)
        alert = ooda.observe(vector, bool(labels[i]))
        if alert:
            alerts_seen += 1
            if alerts_seen <= 3:
                print(f"\n  🚨 ALERT [{alert['severity'].upper()}] score={alert['anomaly_score']:.3f}")
                print(f"     Top feature: {alert['top_feature']} = {alert['top_feature_value']:.1f}")

    # Results
    print("\n" + "="*50)
    print("  SIMULATION RESULTS")
    print("="*50)
    summary = tracker.summary()
    d = summary["detection"]
    r = summary["repair"]
    print(f"  Alerts detected    : {alerts_seen}")
    print(f"  Precision          : {d['precision']:.3f}")
    print(f"  Recall             : {d['recall']:.3f}")
    print(f"  F1-Score           : {d['f1_score']:.3f}")
    print(f"  Repair success rate: {r['repair_success_rate']:.3f}")
    print(f"  MTTR (seconds)     : {r['mttr_seconds']:.3f}")
    print("="*50 + "\n")


def print_metrics():
    from src.utils.metrics import MetricsTracker
    import json
    t = MetricsTracker()
    print(json.dumps(t.summary(), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Autonomous Self-Healing System")
    parser.add_argument("--train", action="store_true", help="Train all models")
    parser.add_argument("--simulate", action="store_true", help="Run demo simulation")
    parser.add_argument("--metrics", action="store_true", help="Print metrics")
    args = parser.parse_args()

    if args.train:
        train_models()
    elif args.simulate:
        run_simulation()
    elif args.metrics:
        print_metrics()
    else:
        start_api()
