"""
utils/data_generator.py
Generates synthetic system metric data for training and simulation.
Simulates healthy behaviour, fault injection, and recovery.
"""
import numpy as np
import pandas as pd
from typing import Tuple, List


FEATURE_NAMES = [
    "cpu_usage",
    "memory_usage",
    "network_latency",
    "error_rate",
    "request_rate",
    "disk_io",
    "thread_count",
    "gc_pause_ms",
    "connection_pool",
    "response_time_ms",
]

FAULT_TYPES = [
    "cpu_spike",
    "memory_leak",
    "network_partition",
    "high_error_rate",
    "service_crash",
    "disk_overload",
    "thread_exhaustion",
]


def generate_normal_metrics(n_samples: int = 1000, seed: int = 42) -> np.ndarray:
    """Generate normal (healthy) system metrics."""
    rng = np.random.default_rng(seed)
    data = np.column_stack([
        rng.normal(40, 10, n_samples).clip(0, 100),    # cpu_usage
        rng.normal(55, 8, n_samples).clip(0, 100),     # memory_usage
        rng.normal(20, 5, n_samples).clip(1, 200),     # network_latency ms
        rng.beta(1, 30, n_samples) * 5,                # error_rate %
        rng.normal(200, 30, n_samples).clip(0, 1000),  # request_rate
        rng.normal(50, 10, n_samples).clip(0, 500),    # disk_io MB/s
        rng.normal(80, 15, n_samples).clip(1, 500),    # thread_count
        rng.exponential(5, n_samples).clip(0, 100),    # gc_pause_ms
        rng.normal(60, 10, n_samples).clip(0, 100),    # connection_pool %
        rng.normal(150, 30, n_samples).clip(10, 5000), # response_time_ms
    ])
    return data


def inject_fault(
    data: np.ndarray,
    fault_type: str = "cpu_spike",
    fault_start: int = None,
    fault_duration: int = 50,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Inject a fault into a metrics array.
    Returns modified data and a binary label array (1=fault, 0=normal).
    """
    rng = np.random.default_rng(seed)
    n = len(data)
    labels = np.zeros(n, dtype=int)

    if fault_start is None:
        fault_start = rng.integers(n // 4, n // 2)

    fault_end = min(fault_start + fault_duration, n)
    labels[fault_start:fault_end] = 1

    data = data.copy()

    if fault_type == "cpu_spike":
        data[fault_start:fault_end, 0] = rng.uniform(85, 100, fault_end - fault_start)
        data[fault_start:fault_end, 9] += rng.uniform(200, 500, fault_end - fault_start)

    elif fault_type == "memory_leak":
        leak = np.linspace(data[fault_start, 1], 98, fault_end - fault_start)
        data[fault_start:fault_end, 1] = leak
        data[fault_start:fault_end, 7] += rng.uniform(20, 80, fault_end - fault_start)

    elif fault_type == "network_partition":
        data[fault_start:fault_end, 2] = rng.uniform(500, 5000, fault_end - fault_start)
        data[fault_start:fault_end, 3] += rng.uniform(10, 40, fault_end - fault_start)

    elif fault_type == "high_error_rate":
        data[fault_start:fault_end, 3] = rng.uniform(20, 60, fault_end - fault_start)
        data[fault_start:fault_end, 9] += rng.uniform(300, 800, fault_end - fault_start)

    elif fault_type == "service_crash":
        data[fault_start:fault_end, 4] = rng.uniform(0, 5, fault_end - fault_start)
        data[fault_start:fault_end, 3] = rng.uniform(40, 90, fault_end - fault_start)

    elif fault_type == "disk_overload":
        data[fault_start:fault_end, 5] = rng.uniform(400, 500, fault_end - fault_start)
        data[fault_start:fault_end, 9] += rng.uniform(100, 400, fault_end - fault_start)

    elif fault_type == "thread_exhaustion":
        data[fault_start:fault_end, 6] = rng.uniform(450, 500, fault_end - fault_start)
        data[fault_start:fault_end, 0] += rng.uniform(20, 40, fault_end - fault_start)

    return data, labels


def create_sequences(
    data: np.ndarray, labels: np.ndarray, sequence_length: int = 50
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice data into overlapping windows for LSTM/CNN input."""
    X, y = [], []
    for i in range(len(data) - sequence_length):
        X.append(data[i : i + sequence_length])
        y.append(labels[i + sequence_length - 1])  # label at end of window
    return np.array(X), np.array(y)


def generate_training_dataset(
    n_normal: int = 5000,
    n_faults_per_type: int = 500,
    sequence_length: int = 50,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a labelled dataset with mixed normal and fault samples.
    Returns X (n, seq_len, features) and y (n,) binary labels.
    """
    all_X, all_y = [], []

    # Normal samples
    normal = generate_normal_metrics(n_normal, seed=seed)
    normal_labels = np.zeros(n_normal, dtype=int)
    X_n, y_n = create_sequences(normal, normal_labels, sequence_length)
    all_X.append(X_n)
    all_y.append(y_n)

    # Fault samples for each fault type
    for i, fault_type in enumerate(FAULT_TYPES):
        base = generate_normal_metrics(n_faults_per_type + sequence_length, seed=seed + i)
        faulted, labels = inject_fault(base, fault_type=fault_type, seed=seed + i)
        X_f, y_f = create_sequences(faulted, labels, sequence_length)
        all_X.append(X_f)
        all_y.append(y_f)

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)

    # Shuffle
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


def generate_live_metrics(n_steps: int = 1, fault: bool = False, fault_type: str = "cpu_spike", seed: int = None) -> np.ndarray:
    """Generate a single or short burst of live metrics (for simulation)."""
    rng = np.random.default_rng(seed)
    data = generate_normal_metrics(n_steps + 1, seed=int(rng.integers(0, 9999)))[:n_steps]
    if fault:
        data, _ = inject_fault(data, fault_type=fault_type, fault_start=0, fault_duration=n_steps, seed=int(rng.integers(0, 9999)))
    return data
