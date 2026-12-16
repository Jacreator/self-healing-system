"""
explainability/engine.py
LIME-based explainability for fault detection and repair decisions.
Provides human-readable justifications stored in audit logs.
"""
import time
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Callable

try:
    import lime
    import lime.lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False

from ..utils.data_generator import FEATURE_NAMES


class ExplainabilityEngine:
    """
    Generates LIME explanations for:
    1. Fault detection decisions (why was this flagged as a fault?)
    2. Repair action selections (why was this repair chosen?)
    """

    def __init__(
        self,
        audit_log_path: str = "logs/audit_explanations.jsonl",
        num_samples: int = 100,
        num_features: int = 5,
    ):
        self.audit_log_path = Path(audit_log_path)
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.num_samples = num_samples
        self.num_features = num_features
        self._lime_explainer = None
        self._explanation_cache: List[dict] = []

    # ──────────────────────────────────────────
    # Setup LIME
    # ──────────────────────────────────────────
    def fit(self, training_data: np.ndarray) -> None:
        """
        Fit the LIME explainer on training data.
        training_data: shape (n, n_features) — use the last timestep of sequences.
        """
        if not LIME_AVAILABLE:
            print("[Explainability] LIME not available — using rule-based explanations.")
            self._training_data = training_data
            return

        self._lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=training_data,
            feature_names=FEATURE_NAMES,
            class_names=["normal", "fault"],
            mode="classification",
            discretize_continuous=True,
            random_state=42,
        )
        print("[Explainability] LIME explainer fitted.")

    # ──────────────────────────────────────────
    # Explain detection decision
    # ──────────────────────────────────────────
    def explain_detection(
        self,
        sequence: np.ndarray,
        predict_fn: Callable,
        alert: dict,
    ) -> dict:
        """
        Generate a LIME explanation for a fault detection decision.

        sequence : (seq_len, n_features) — the input window
        predict_fn: callable that takes (n, n_features) → (n, 2) probabilities
        alert    : the alert dict produced by the detector
        """
        # Use the last timestep as the representative feature vector
        instance = sequence[-1]

        if LIME_AVAILABLE and self._lime_explainer is not None:
            explanation = self._lime_explainer.explain_instance(
                data_row=instance,
                predict_fn=predict_fn,
                num_samples=self.num_samples,
                num_features=self.num_features,
            )
            feature_weights = explanation.as_list()
        else:
            feature_weights = self._rule_based_weights(instance, alert)

        result = self._format_explanation(
            kind="detection",
            alert=alert,
            feature_weights=feature_weights,
            instance=instance,
        )
        self._log(result)
        return result

    def explain_repair(
        self,
        alert: dict,
        repair_result: dict,
    ) -> dict:
        """
        Generate a plain-language explanation for a repair action decision.
        """
        action = repair_result.get("action", "unknown")
        top_feature = alert.get("top_feature", "unknown")
        score = alert.get("anomaly_score", 0)
        severity = alert.get("severity", "unknown")

        rationale = (
            f"The system detected a '{severity}' severity anomaly "
            f"(score: {score:.2f}). The metric '{top_feature}' showed the "
            f"highest deviation from normal. Based on learned repair policies, "
            f"'{action}' was selected as it historically reduces recovery time "
            f"for this pattern."
        )

        result = {
            "kind": "repair",
            "timestamp": time.time(),
            "alert_id": alert.get("alert_id"),
            "repair_id": repair_result.get("repair_id"),
            "action": action,
            "rationale": rationale,
            "confidence": self._repair_confidence(action, top_feature),
            "audit_trail": {
                "anomaly_score": score,
                "severity": severity,
                "trigger_feature": top_feature,
                "trigger_value": alert.get("top_feature_value"),
                "trigger_z_score": alert.get("top_feature_z_score"),
                "mode": repair_result.get("mode", "heuristic"),
            },
        }
        self._log(result)
        return result

    # ──────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────
    def _rule_based_weights(self, instance: np.ndarray, alert: dict) -> List:
        """Simple z-score-based weight fallback when LIME is unavailable."""
        mean = np.array([40, 55, 20, 2, 200, 50, 80, 5, 60, 150], dtype=float)
        std  = np.array([10,  8,  5, 1,  30, 10, 15, 3, 10,  30], dtype=float)
        z = (instance - mean) / (std + 1e-9)
        weights = [(FEATURE_NAMES[i], float(z[i])) for i in range(min(len(instance), len(FEATURE_NAMES)))]
        weights.sort(key=lambda x: abs(x[1]), reverse=True)
        return weights[:self.num_features]

    def _format_explanation(
        self,
        kind: str,
        alert: dict,
        feature_weights: list,
        instance: np.ndarray,
    ) -> dict:
        readable = []
        for feat, weight in feature_weights:
            direction = "elevated" if weight > 0 else "suppressed"
            # LIME labels look like "43.15 < disk_io <= 50.15"; pull out the feature name
            feat_clean = next((n for n in FEATURE_NAMES if n in feat), feat)
            readable.append(f"'{feat_clean}' is {direction} (contribution: {weight:+.3f})")

        return {
            "kind": kind,
            "timestamp": time.time(),
            "alert_id": alert.get("alert_id"),
            "anomaly_score": alert.get("anomaly_score"),
            "severity": alert.get("severity"),
            # This is only called for windows the detector has already flagged
            "decision": "FAULT DETECTED",
            "top_contributing_features": feature_weights,
            "human_readable": "; ".join(readable),
            "lime_available": LIME_AVAILABLE and self._lime_explainer is not None,
        }

    @staticmethod
    def _repair_confidence(action: str, feature: str) -> str:
        """Rough confidence level for repair-action justification."""
        high_confidence = {
            ("restart_container", "cpu_usage"),
            ("clear_cache", "memory_usage"),
            ("reroute_traffic", "network_latency"),
            ("throttle_requests", "error_rate"),
            ("scale_replicas", "request_rate"),
            ("increase_resources", "disk_io"),
        }
        if (action, feature) in high_confidence:
            return "high"
        return "medium"

    def _log(self, record: dict) -> None:
        self._explanation_cache.append(record)
        with open(self.audit_log_path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")

    # ──────────────────────────────────────────
    # Reports
    # ──────────────────────────────────────────
    def get_recent_explanations(self, n: int = 10) -> List[dict]:
        return self._explanation_cache[-n:]

    def get_audit_summary(self) -> dict:
        total = len(self._explanation_cache)
        detections = sum(1 for e in self._explanation_cache if e.get("kind") == "detection")
        repairs = sum(1 for e in self._explanation_cache if e.get("kind") == "repair")
        return {
            "total_explanations": total,
            "detection_explanations": detections,
            "repair_explanations": repairs,
            "audit_log": str(self.audit_log_path),
        }