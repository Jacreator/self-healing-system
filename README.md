# Autonomous Self-Healing Software Architecture
### AI-Driven Fault Detection and Runtime Repair in Distributed Systems

**MSc Research Project — James**

---

## Project Overview

This system implements an AI-driven autonomous self-healing architecture for distributed computing environments. It combines:

- **Deep Learning (CNN + LSTM)** for real-time fault detection
- **Reinforcement Learning (PPO)** for runtime repair decision-making
- **Explainability Engine (LIME)** for transparent AI decisions
- **Kafka Middleware Bus** for event-driven communication
- **REST API + Dashboard** for monitoring and control

---

## Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                 Self-Healing System Architecture                │
├──────────────┬───────────────┬──────────────┬─────────────────┤
│ Fault        │ Repair        │ Explainability│ Dashboard &     │
│ Detector     │ Coordinator   │ Engine        │ REST API        │
│ (CNN + LSTM) │ (PPO / RL)    │ (LIME)        │ (FastAPI)       │
├──────────────┴───────────────┴──────────────┴─────────────────┤
│                     Middleware Bus (Kafka / In-Memory)          │
├────────────────────────────────────────────────────────────────┤
│                 Kubernetes Orchestration Layer                   │
└────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
self-healing-system/
├── src/
│   ├── detector/           # Fault detection (CNN + LSTM)
│   ├── repair/             # RL-based repair coordinator
│   ├── explainability/     # LIME explainability engine
│   ├── middleware/         # Event bus and message routing
│   ├── dashboard/          # FastAPI REST endpoints
│   └── utils/              # Shared utilities
├── config/                 # Configuration files
├── tests/                  # Unit and integration tests
├── scripts/                # Setup and run scripts
├── k8s/                    # Kubernetes manifests
├── docs/                   # Additional documentation
├── requirements.txt
├── run.py                  # Single entry point to start everything
└── README.md
```

---

## Quick Start (5 Steps)

See the full guide below or run:

```bash
python run.py
```

Then open: http://localhost:8000/docs

---

## Technologies

| Component        | Technology         | Why                                      |
|------------------|--------------------|------------------------------------------|
| Fault Detection  | Python + TensorFlow| CNN+LSTM for time-series log analysis    |
| Repair Agent     | Python + Stable-Baselines3 | PPO reinforcement learning        |
| Explainability   | LIME               | Model-agnostic interpretable explanations|
| API / Dashboard  | FastAPI            | Lightweight, async REST API              |
| Message Bus      | In-memory (Kafka-ready) | Decoupled event-driven architecture |
| Orchestration    | Kubernetes YAML    | Production deployment manifests          |
| Metrics          | Prometheus-ready   | MTTR, precision, recall, F1 tracking     |

---

## Research Metrics Tracked

- **Precision / Recall / F1-score** — Fault detection accuracy
- **MTTD** — Mean Time to Detection
- **MTTR** — Mean Time to Recovery
- **Repair Success Rate** — % faults resolved without human intervention
- **Resource Overhead** — CPU/memory delta vs. baseline
- **Explainability Score** — Likert-scale clarity of LIME outputs
