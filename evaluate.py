"""
evaluate.py
Fault-injection evaluation for the dissertation (Chapter Four, Tables 4.4 to 4.9).

What it does
  1. Loads the trained detector from models/ (run `python run.py --train` first).
  2. Builds the static +/-3 sigma baseline from 5,000 fault-free observations.
  3. For each of the 7 fault types, creates one 200-step stream with the fault
     injected at step 80 for 80 steps.
  4. Streams each step through FaultDetectorService (same path as the live system),
     sends every alert to the RepairCoordinator and the ExplainabilityEngine,
     and times the alert-to-repair loop.
  5. Scores the baseline on the same windows.
  6. Writes CSV/JSON results to results/ and prints the tables.

Usage
  python evaluate.py                      # threshold taken from the model (0.65 by default)
  python evaluate.py --threshold 0.5      # set the threshold you report in Chapter Three
  python evaluate.py --use-ppo            # try to use models/repair_agent.zip
  python evaluate.py --lime               # also record LIME weights for each alert (slower)
"""
import os
import sys
import json
import time
import argparse
import platform
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils.data_generator import (
    FEATURE_NAMES, FAULT_TYPES, generate_normal_metrics, inject_fault,
)
from src.utils.metrics import MetricsTracker
from src.detector.model import FaultDetectorModel, TF_AVAILABLE
from src.detector.service import FaultDetectorService
from src.repair.coordinator import RepairCoordinator
from src.explainability.engine import ExplainabilityEngine

STREAM_LEN = 200
FAULT_START = 80
FAULT_LEN = 80
WINDOW = 50
REQUIRED_AUDIT_FIELDS = [
    "trigger_feature", "trigger_value", "trigger_z_score",
    "anomaly_score", "mode",
]  # plus the selected action, checked separately (six fields in total)


def confusion(pred, truth):
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    tn = int((~pred & ~truth).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, alerts=tp + fp,
                precision=round(prec, 4), recall=round(rec, 4), f1=round(f1, 4))


def detection_delay(pred, steps):
    """Steps from fault start to the first alert inside the fault (None if never)."""
    for p, s in zip(pred, steps):
        if p and FAULT_START <= s < FAULT_START + FAULT_LEN:
            return int(s - FAULT_START)
    return None


def print_table(title, rows, cols):
    print(f"\n{title}")
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r.get(c, "")) for c in cols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=None,
                    help="Detector threshold tau. Default: the model's own value (0.65).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--out", default="results")
    ap.add_argument("--use-ppo", action="store_true")
    ap.add_argument("--lime", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)  # makes the simulated repair success draws repeatable

    # ---------------- Detector ----------------
    detector = FaultDetectorModel(model_dir=args.model_dir)
    if args.threshold is not None:
        detector.threshold = args.threshold
    if not detector.load():
        sys.exit("No trained detector found in models/. Run: python run.py --train")
    tau = detector.threshold

    # Footprint
    footprint = {}
    if TF_AVAILABLE and detector.model is not None:
        import tensorflow as tf
        footprint["total_params"] = int(detector.model.count_params())
        footprint["trainable_params"] = int(sum(
            tf.keras.backend.count_params(w) for w in detector.model.trainable_weights))
        h5 = Path(args.model_dir) / "detector.h5"
        if h5.exists():
            footprint["model_size_mb"] = round(h5.stat().st_size / 1e6, 2)
    probe = generate_normal_metrics(WINDOW, seed=999)[np.newaxis, ...]
    detector.predict_score(probe)  # warm-up call, not timed
    times = []
    for _ in range(50):
        t0 = time.perf_counter()
        detector.predict_score(probe)
        times.append((time.perf_counter() - t0) * 1000)
    footprint["inference_ms_mean"] = round(float(np.mean(times)), 1)
    footprint["inference_ms_p95"] = round(float(np.percentile(times, 95)), 1)

    # ---------------- Baseline (+/-3 sigma) ----------------
    healthy = generate_normal_metrics(5000, seed=args.seed)
    mu, sd = healthy.mean(axis=0), healthy.std(axis=0)

    # ---------------- Repair and explanation ----------------
    coordinator = RepairCoordinator(model_dir=args.model_dir)
    ppo_loaded = False
    if args.use_ppo:
        try:
            ppo_loaded = coordinator.load()
        except Exception as e:  # e.g. the segmentation fault seen before is not catchable,
            print(f"[Eval] PPO load failed: {e}")  # but ordinary errors are
    xai = ExplainabilityEngine(audit_log_path=str(out / "audit_explanations.jsonl"))
    # Start each run with empty log files so results from earlier runs are not mixed in
    for name in ("audit_explanations.jsonl", "detections.jsonl"):
        if (out / name).exists():
            (out / name).unlink()
    if args.lime:
        # Fit LIME on the same rows as run.py: the last step of each training window
        from src.utils.data_generator import generate_training_dataset
        X_all, _ = generate_training_dataset(n_normal=5000, n_faults_per_type=500)
        xai.fit(X_all[: int(len(X_all) * 0.8), -1, :])

    det_rows, base_rows, rep_rows, audit_records, latencies = [], [], [], [], []

    for i, ft in enumerate(FAULT_TYPES):
        stream_seed = 1000 + i
        stream = generate_normal_metrics(STREAM_LEN, seed=stream_seed)
        data, labels = inject_fault(stream, ft, fault_start=FAULT_START,
                                    fault_duration=FAULT_LEN, seed=stream_seed)

        tracker = MetricsTracker(audit_log_path=str(out / "detections.jsonl"))
        service = FaultDetectorService(detector, tracker, sequence_length=WINDOW)

        steps, truth, pred, base_pred = [], [], [], []
        repairs = []
        for t in range(STREAM_LEN):
            alert = service.ingest(data[t], ground_truth=bool(labels[t]))
            if t < WINDOW - 1:
                continue  # window not full yet
            steps.append(t)
            truth.append(bool(labels[t]))
            pred.append(alert is not None)
            base_pred.append(bool((np.abs(data[t] - mu) / sd > 3).any()))

            if alert is not None:
                t0 = time.perf_counter()
                result = coordinator.execute_repair(alert)
                record = xai.explain_repair(alert, result)
                latencies.append((time.perf_counter() - t0) * 1000)
                if args.lime and xai._lime_explainer is not None:
                    window = np.array(service._buffer)

                    def predict_fn(rows, window=window):
                        seqs = np.repeat(window[np.newaxis], len(rows), axis=0)
                        seqs[:, -1, :] = rows
                        p = detector.predict_score(seqs)
                        return np.column_stack([1 - p, p])
                    xai.explain_detection(window, predict_fn, alert)
                record["fault_type"] = ft
                record["step"] = t
                repairs.append(result)
                audit_records.append(record)

        d = confusion(pred, truth)
        d.update(fault_type=ft, windows=len(steps), delay_steps=detection_delay(pred, steps))
        det_rows.append(d)

        b = confusion(base_pred, truth)
        b.update(fault_type=ft, windows=len(steps), delay_steps=detection_delay(base_pred, steps))
        base_rows.append(b)

        n = len(repairs)
        ok = sum(r["success"] for r in repairs)
        actions = {}
        for r in repairs:
            actions[r["action"]] = actions.get(r["action"], 0) + 1
        rep_rows.append(dict(
            fault_type=ft, repairs=n, successful=ok,
            success_rate=round(ok / n, 3) if n else None,
            mean_duration_s=round(float(np.mean([r["duration_seconds"] for r in repairs])), 3) if n else None,
            actions=actions,
        ))

    # ---------------- Summaries ----------------
    def mean_of(rows, key):
        vals = [r[key] for r in rows if r[key] is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    comparison = {
        "cnn_lstm": {k: mean_of(det_rows, k) for k in ("precision", "recall", "f1", "delay_steps")},
        "baseline": {k: mean_of(base_rows, k) for k in ("precision", "recall", "f1", "delay_steps")},
    }

    def complete(rec):
        a = rec.get("audit_trail", {})
        return rec.get("action") is not None and all(a.get(f) is not None for f in REQUIRED_AUDIT_FIELDS)

    total_alerts = sum(r["alerts"] for r in det_rows)
    total_repairs = sum(r["repairs"] for r in rep_rows)
    total_ok = sum(r["successful"] for r in rep_rows)
    summary = {
        "settings": {
            "threshold_tau": tau, "seed": args.seed, "stream_length": STREAM_LEN,
            "fault_start": FAULT_START, "fault_length": FAULT_LEN, "window": WINDOW,
            "coordinator_mode": "rl" if ppo_loaded else "heuristic",
            "lime_recorded": bool(args.lime),
        },
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor(), "numpy": np.__version__,
        },
        "footprint": footprint,
        "comparison": comparison,
        "repair": {
            "alerts": total_alerts, "repairs": total_repairs,
            "linked_share": round(total_repairs / total_alerts, 4) if total_alerts else None,
            "success_pooled": round(total_ok / total_repairs, 4) if total_repairs else None,
            "success_mean_of_fault_types": mean_of(rep_rows, "success_rate"),
            "loop_latency_ms_mean": round(float(np.mean(latencies)), 1) if latencies else None,
        },
        "audit": {
            "records": len(audit_records),
            "coverage": round(len(audit_records) / total_repairs, 4) if total_repairs else None,
            "complete_records": sum(complete(r) for r in audit_records),
        },
    }
    from importlib.metadata import version, PackageNotFoundError
    for lib in ("tensorflow", "stable-baselines3", "torch", "gymnasium", "lime", "scikit-learn"):
        try:
            summary["environment"][lib] = version(lib)
        except PackageNotFoundError:
            summary["environment"][lib] = "not installed"

    # ---------------- Save ----------------
    import csv
    def save_csv(name, rows):
        keys = list(rows[0].keys())
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()})
    save_csv("detection_cnn_lstm.csv", det_rows)
    save_csv("detection_baseline.csv", base_rows)
    save_csv("repair_by_fault.csv", rep_rows)
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(out / "audit_sample.json", "w") as f:
        sample = {}
        for r in audit_records:
            sample.setdefault(r["fault_type"], r)
        json.dump(list(sample.values()), f, indent=2, default=str)

    # ---------------- Print ----------------
    cols = ["fault_type", "windows", "alerts", "tp", "fp", "fn", "precision", "recall", "f1", "delay_steps"]
    print_table(f"CNN-LSTM detector (tau = {tau})  -> Table 4.4", det_rows, cols)
    print_table("Static +/-3 sigma baseline  -> Table 4.5", base_rows, cols)
    print_table("Repair by fault type  -> Table 4.8", rep_rows,
                ["fault_type", "repairs", "successful", "success_rate", "mean_duration_s", "actions"])
    print("\nSummary  -> Tables 4.5, 4.10 and Section 4.1.3")
    print(json.dumps({k: summary[k] for k in ("settings", "footprint", "comparison", "repair", "audit")}, indent=2))
    print(f"\nAll results saved in {out.resolve()}")


if __name__ == "__main__":
    main()