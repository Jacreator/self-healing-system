"""
middleware/bus.py
Lightweight in-memory event bus (OODA middleware layer).
Kafka-compatible interface — swap `mode` to 'kafka' for production.
"""
import time
import asyncio
import json
from collections import defaultdict, deque
from typing import Callable, Dict, List, Optional, Any


class EventBus:
    """
    Decoupled publish-subscribe message bus.
    Topics: fault-alerts | repair-actions | system-metrics | audit-log
    """

    def __init__(self, mode: str = "in_memory", max_queue: int = 1000):
        self.mode = mode
        self.max_queue = max_queue
        self._queues: Dict[str, deque] = defaultdict(lambda: deque(maxlen=max_queue))
        self._subscribers: Dict[str, List[Callable]] = defaultdict(list)
        self._message_count = 0
        self._dropped_count = 0

    # ──────────────────────────────────────────
    # Publish
    # ──────────────────────────────────────────
    def publish(self, topic: str, message: Any) -> None:
        """Publish a message to a topic (sync)."""
        envelope = {
            "topic": topic,
            "timestamp": time.time(),
            "seq": self._message_count,
            "payload": message,
        }
        self._message_count += 1

        # Drop if queue full
        if len(self._queues[topic]) >= self.max_queue:
            self._dropped_count += 1
            return

        self._queues[topic].append(envelope)

        # Notify synchronous subscribers
        for handler in self._subscribers[topic]:
            try:
                handler(envelope)
            except Exception as e:
                print(f"[Bus] Subscriber error on topic '{topic}': {e}")

    async def publish_async(self, topic: str, message: Any) -> None:
        """Async publish — notifies async subscribers."""
        envelope = {
            "topic": topic,
            "timestamp": time.time(),
            "seq": self._message_count,
            "payload": message,
        }
        self._message_count += 1
        self._queues[topic].append(envelope)

        for handler in self._subscribers[topic]:
            if asyncio.iscoroutinefunction(handler):
                await handler(envelope)
            else:
                handler(envelope)

    # ──────────────────────────────────────────
    # Subscribe
    # ──────────────────────────────────────────
    def subscribe(self, topic: str, handler: Callable) -> None:
        """Register a handler for a topic."""
        self._subscribers[topic].append(handler)

    def unsubscribe(self, topic: str, handler: Callable) -> None:
        if handler in self._subscribers[topic]:
            self._subscribers[topic].remove(handler)

    # ──────────────────────────────────────────
    # Consume (polling)
    # ──────────────────────────────────────────
    def consume(self, topic: str, n: int = 1) -> List[dict]:
        """Consume up to n messages from a topic queue."""
        results = []
        for _ in range(n):
            if self._queues[topic]:
                results.append(self._queues[topic].popleft())
        return results

    def peek(self, topic: str, n: int = 10) -> List[dict]:
        """Peek at the last n messages without consuming."""
        q = self._queues[topic]
        items = list(q)
        return items[-n:] if len(items) >= n else items

    # ──────────────────────────────────────────
    # Stats
    # ──────────────────────────────────────────
    def stats(self) -> dict:
        return {
            "mode": self.mode,
            "total_published": self._message_count,
            "dropped": self._dropped_count,
            "queue_depths": {
                topic: len(q) for topic, q in self._queues.items()
            },
            "subscriber_counts": {
                topic: len(handlers)
                for topic, handlers in self._subscribers.items()
            },
        }

    def queue_depth(self, topic: str) -> int:
        return len(self._queues[topic])


# ──────────────────────────────────────────────────────────────────────────────
# OODA Orchestrator
# Ties together: Observe → Orient → Decide → Act
# ──────────────────────────────────────────────────────────────────────────────
class OODAOrchestrator:
    """
    Implements the Observe-Orient-Decide-Act control loop.
    Wires the detector, repair coordinator, and explainability engine together.
    """

    TOPICS = {
        "metrics":  "system-metrics",
        "alerts":   "fault-alerts",
        "repairs":  "repair-actions",
        "audit":    "audit-log",
    }

    def __init__(self, bus: EventBus, detector_service, repair_coordinator, explainability_engine):
        self.bus = bus
        self.detector = detector_service
        self.repair = repair_coordinator
        self.explainability = explainability_engine
        self._loop_count = 0
        self._loop_latencies: List[float] = []

        # Wire: when detector emits a fault → trigger repair via bus
        self.detector.on_fault = self._on_fault_detected

    # ──────────────────────────────────────────
    # O: Observe — ingest metrics
    # ──────────────────────────────────────────
    def observe(self, metric_vector, ground_truth: bool = False):
        """Feed raw metrics into the detector."""
        self.bus.publish(self.TOPICS["metrics"], {
            "vector": metric_vector.tolist() if hasattr(metric_vector, "tolist") else metric_vector,
            "ground_truth": ground_truth,
        })
        return self.detector.ingest(metric_vector, ground_truth)

    # ──────────────────────────────────────────
    # ODA: Orient → Decide → Act  (triggered on fault)
    # ──────────────────────────────────────────
    def _on_fault_detected(self, alert: dict):
        t0 = time.time()

        # Publish alert to bus
        self.bus.publish(self.TOPICS["alerts"], alert)

        # Decide + Act
        repair_result = self.repair.execute_repair(alert)

        # Publish repair action
        self.bus.publish(self.TOPICS["repairs"], repair_result)

        # Explain
        explanation = self.explainability.explain_repair(alert, repair_result)
        self.bus.publish(self.TOPICS["audit"], explanation)

        latency = time.time() - t0
        self._loop_latencies.append(latency)
        self._loop_count += 1

    # ──────────────────────────────────────────
    # Stats
    # ──────────────────────────────────────────
    def ooda_stats(self) -> dict:
        avg_latency = (
            sum(self._loop_latencies) / len(self._loop_latencies)
            if self._loop_latencies else 0.0
        )
        return {
            "total_ooda_cycles": self._loop_count,
            "avg_loop_latency_ms": round(avg_latency * 1000, 2),
            "bus_stats": self.bus.stats(),
        }
