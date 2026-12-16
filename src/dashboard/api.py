"""
dashboard/api.py
FastAPI REST API — the user-facing interface for the self-healing system.
Endpoints expose: metrics, alerts, repairs, explanations, system status.
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import numpy as np
import time

# ─── App setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Autonomous Self-Healing System API",
    description=(
        "AI-driven fault detection and runtime repair for distributed systems.\n\n"
        "Research project — MSc Proposal by James.\n\n"
        "**Technologies**: CNN-LSTM fault detector · PPO RL repair · LIME explainability"
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Lazy-loaded system components ────────────────────────────────────────────
_system = {}


def get_system():
    """Lazy-initialise system components on first request."""
    if _system:
        return _system
    from ..detector.model import FaultDetectorModel
    from ..detector.service import FaultDetectorService
    from ..repair.coordinator import RepairCoordinator
    from ..explainability.engine import ExplainabilityEngine
    from ..middleware.bus import EventBus, OODAOrchestrator
    from ..utils.metrics import MetricsTracker
    from ..utils.data_generator import generate_training_dataset

    print("[API] Initialising system components...")

    tracker = MetricsTracker()
    model = FaultDetectorModel(sequence_length=50, n_features=10, threshold=0.65)

    # Try to load pre-trained; otherwise train quickly on synthetic data
    if not model.load():
        print("[API] Training detector on synthetic data...")
        X, y = generate_training_dataset(n_normal=2000, n_faults_per_type=200)
        split = int(len(X) * 0.8)
        model.train(X[:split], y[:split], X[split:], y[split:], epochs=5)

    detector = FaultDetectorService(model, tracker)
    repair = RepairCoordinator()
    explainability = ExplainabilityEngine()

    # Fit explainability on training data
    X, _ = generate_training_dataset(n_normal=500, n_faults_per_type=50)
    explainability.fit(X[:, -1, :])  # last timestep of each sequence

    bus = EventBus()
    ooda = OODAOrchestrator(bus, detector, repair, explainability)

    _system.update({
        "tracker": tracker,
        "model": model,
        "detector": detector,
        "repair": repair,
        "explainability": explainability,
        "bus": bus,
        "ooda": ooda,
    })
    print("[API] System ready.")
    return _system


# ─── Request / Response models ─────────────────────────────────────────────────
class MetricInput(BaseModel):
    """Raw system metrics for real-time ingestion."""
    cpu_usage: float = 40.0
    memory_usage: float = 55.0
    network_latency: float = 20.0
    error_rate: float = 2.0
    request_rate: float = 200.0
    disk_io: float = 50.0
    thread_count: float = 80.0
    gc_pause_ms: float = 5.0
    connection_pool: float = 60.0
    response_time_ms: float = 150.0
    ground_truth_fault: bool = False


class SimulationRequest(BaseModel):
    """Run a simulated fault scenario."""
    fault_type: str = "cpu_spike"
    n_steps: int = 100
    fault_start: int = 40


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/", tags=["Info"])
def root():
    return {
        "system": "Autonomous Self-Healing Architecture",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["Info"])
def health():
    sys = get_system()
    return {
        "status": "healthy",
        "detector_trained": sys["model"].is_trained,
        "buffer_fill_pct": sys["detector"].buffer_fill_pct(),
        "timestamp": time.time(),
    }


# ─── Ingestion ────────────────────────────────────────────────────────────────
@app.post("/ingest", tags=["Detection"])
def ingest_metrics(data: MetricInput):
    """
    Push a single system metric vector into the detection pipeline.
    Returns an alert if a fault is detected.
    """
    sys = get_system()
    vector = np.array([
        data.cpu_usage, data.memory_usage, data.network_latency, data.error_rate,
        data.request_rate, data.disk_io, data.thread_count, data.gc_pause_ms,
        data.connection_pool, data.response_time_ms,
    ], dtype=np.float32)

    alert = sys["ooda"].observe(vector, data.ground_truth_fault)

    return {
        "ingested": True,
        "buffer_fill_pct": sys["detector"].buffer_fill_pct(),
        "alert": alert,
    }


# ─── Alerts ───────────────────────────────────────────────────────────────────
@app.get("/alerts", tags=["Detection"])
def get_alerts(n: int = 10):
    """Retrieve the most recent fault alerts."""
    sys = get_system()
    return {"alerts": sys["detector"].get_recent_alerts(n)}


# ─── Repair ───────────────────────────────────────────────────────────────────
@app.get("/repairs", tags=["Repair"])
def get_repairs(n: int = 10):
    """Retrieve the most recent repair actions."""
    sys = get_system()
    return {
        "repairs": sys["repair"].get_repair_log(n),
        "stats": sys["repair"].get_stats(),
    }


@app.post("/repair/manual", tags=["Repair"])
def manual_repair(alert_payload: Dict[str, Any]):
    """Manually trigger a repair for a given alert payload."""
    sys = get_system()
    result = sys["repair"].execute_repair(alert_payload)
    return {"repair_result": result}


# ─── Explainability ───────────────────────────────────────────────────────────
@app.get("/explanations", tags=["Explainability"])
def get_explanations(n: int = 10):
    """Retrieve recent LIME explanations."""
    sys = get_system()
    return {
        "explanations": sys["explainability"].get_recent_explanations(n),
        "audit_summary": sys["explainability"].get_audit_summary(),
    }


# ─── Metrics & Research ───────────────────────────────────────────────────────
@app.get("/metrics", tags=["Research Metrics"])
def get_research_metrics():
    """
    Return all research performance metrics:
    Precision, Recall, F1, MTTD, MTTR, Repair Success Rate, Resource Overhead.
    """
    sys = get_system()
    return sys["tracker"].summary()


@app.get("/metrics/bus", tags=["Research Metrics"])
def get_bus_metrics():
    """Return middleware bus and OODA loop statistics."""
    sys = get_system()
    return sys["ooda"].ooda_stats()


# ─── Simulation ───────────────────────────────────────────────────────────────
@app.post("/simulate", tags=["Simulation"])
def run_simulation(req: SimulationRequest, background_tasks: BackgroundTasks):
    """
    Run a synthetic fault injection simulation in the background.
    Injects `fault_type` at step `fault_start` for `n_steps` total.
    """
    background_tasks.add_task(_run_sim, req)
    return {
        "status": "simulation_started",
        "fault_type": req.fault_type,
        "n_steps": req.n_steps,
        "fault_start": req.fault_start,
        "note": "Poll /alerts and /repairs to see results.",
    }


def _run_sim(req: SimulationRequest):
    from ..utils.data_generator import generate_normal_metrics, inject_fault, FAULT_TYPES
    import time as t

    fault_type = req.fault_type if req.fault_type in FAULT_TYPES else FAULT_TYPES[0]
    normal = generate_normal_metrics(req.n_steps, seed=int(t.time()))
    faulted, labels = inject_fault(
        normal, fault_type=fault_type,
        fault_start=req.fault_start,
        fault_duration=req.n_steps - req.fault_start,
    )
    sys = get_system()
    for i in range(req.n_steps):
        vector = faulted[i].astype(np.float32)
        sys["ooda"].observe(vector, bool(labels[i]))
        t.sleep(0.05)  # 50 ms between steps
