"""
repair/coordinator.py
Reinforcement Learning-based runtime repair coordinator.
Uses a Gymnasium environment + PPO agent (via stable-baselines3).
Falls back to a rule-based heuristic if RL libraries are unavailable.
"""
import time
import uuid
import numpy as np
from typing import Optional, List, Tuple, Dict

try:
    import gymnasium as gym
    from gymnasium import spaces
    GYM_AVAILABLE = True
except ImportError:
    GYM_AVAILABLE = False

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_checker import check_env
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False


# ──────────────────────────────────────────────────────────────────────────────
# Action space
# ──────────────────────────────────────────────────────────────────────────────
REPAIR_ACTIONS = [
    "restart_container",
    "scale_replicas",
    "reroute_traffic",
    "clear_cache",
    "rollback_deployment",
    "throttle_requests",
    "increase_resources",
    "isolate_service",
]

ACTION_DESCRIPTIONS = {
    "restart_container":   "Restart the affected microservice container",
    "scale_replicas":      "Increase replica count to absorb load",
    "reroute_traffic":     "Redirect traffic away from faulty node",
    "clear_cache":         "Flush stale cache to free memory",
    "rollback_deployment": "Revert to last known-good deployment",
    "throttle_requests":   "Apply rate-limiting to reduce load",
    "increase_resources":  "Allocate additional CPU/memory",
    "isolate_service":     "Circuit-break the failing service",
}


# ──────────────────────────────────────────────────────────────────────────────
# Gymnasium Environment
# ──────────────────────────────────────────────────────────────────────────────
class DistributedSystemEnv(gym.Env if GYM_AVAILABLE else object):
    """
    Simulated distributed system environment for RL training.
    State  : 10-dim system metrics (normalised)
    Action : discrete — one of 8 repair actions
    Reward : based on MTTR reduction and resource cost
    """
    metadata = {"render_modes": []}

    def __init__(self):
        if not GYM_AVAILABLE:
            return
        super().__init__()
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(10,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(len(REPAIR_ACTIONS))
        self._state = np.zeros(10, dtype=np.float32)
        self._fault_active = False
        self._steps = 0
        self._max_steps = 200
        self._fault_severity = 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._state = self._sample_normal_state()
        self._fault_active = True
        self._steps = 0
        self._fault_severity = float(np.random.uniform(0.5, 1.0))
        self._inject_fault()
        return self._state, {}

    def step(self, action: int):
        self._steps += 1
        action_name = REPAIR_ACTIONS[action]
        reward, healed = self._apply_action(action_name)

        if healed:
            self._fault_active = False
            self._state = self._sample_normal_state()

        terminated = healed or self._steps >= self._max_steps
        truncated = self._steps >= self._max_steps and not healed
        info = {"action_name": action_name, "healed": healed, "steps": self._steps}
        return self._state, reward, terminated, truncated, info

    def _sample_normal_state(self) -> np.ndarray:
        return np.array([
            np.random.uniform(0.30, 0.60),  # cpu
            np.random.uniform(0.40, 0.70),  # memory
            np.random.uniform(0.01, 0.10),  # latency
            np.random.uniform(0.00, 0.05),  # error_rate
            np.random.uniform(0.20, 0.80),  # request_rate
            np.random.uniform(0.10, 0.50),  # disk_io
            np.random.uniform(0.10, 0.30),  # threads
            np.random.uniform(0.01, 0.05),  # gc_pause
            np.random.uniform(0.40, 0.80),  # connection_pool
            np.random.uniform(0.10, 0.30),  # response_time
        ], dtype=np.float32)

    def _inject_fault(self):
        s = self._fault_severity
        fault_type = np.random.randint(0, 7)
        if fault_type == 0:   # cpu spike
            self._state[0] = min(1.0, 0.85 + s * 0.15)
            self._state[9] += s * 0.4
        elif fault_type == 1:  # memory leak
            self._state[1] = min(1.0, 0.90 + s * 0.10)
            self._state[7] += s * 0.3
        elif fault_type == 2:  # network
            self._state[2] = min(1.0, 0.70 + s * 0.30)
            self._state[3] += s * 0.2
        elif fault_type == 3:  # error rate
            self._state[3] = min(1.0, 0.50 + s * 0.40)
        elif fault_type == 4:  # crash
            self._state[4] = max(0.0, self._state[4] - s * 0.8)
            self._state[3] = min(1.0, 0.60 + s * 0.30)
        elif fault_type == 5:  # disk
            self._state[5] = min(1.0, 0.85 + s * 0.15)
        else:                  # thread exhaustion
            self._state[6] = min(1.0, 0.90 + s * 0.10)
        self._state = np.clip(self._state, 0.0, 1.0)
        self._fault_type_idx = fault_type

    def _apply_action(self, action_name: str) -> Tuple[float, bool]:
        """Compute reward and determine if action healed the fault."""
        fault_idx = getattr(self, "_fault_type_idx", 0)
        # Optimal action map
        optimal = {
            0: "restart_container",    # cpu spike
            1: "clear_cache",          # memory leak
            2: "reroute_traffic",      # network
            3: "throttle_requests",    # error rate
            4: "rollback_deployment",  # crash
            5: "increase_resources",   # disk
            6: "scale_replicas",       # threads
        }
        is_optimal = (action_name == optimal.get(fault_idx))
        heal_prob = 0.85 if is_optimal else 0.25
        healed = np.random.random() < heal_prob

        # Reward shaping
        if healed and is_optimal:
            reward = 10.0 - self._steps * 0.05   # fast optimal repair
        elif healed:
            reward = 5.0 - self._steps * 0.1     # slow but successful
        else:
            reward = -1.0                          # failed attempt

        # Penalise resource-heavy actions
        if action_name in ("scale_replicas", "increase_resources"):
            reward -= 0.5

        return reward, healed

    def render(self):
        pass


# ──────────────────────────────────────────────────────────────────────────────
# Repair Coordinator
# ──────────────────────────────────────────────────────────────────────────────
class RepairCoordinator:
    """
    Selects and executes repair actions for detected faults.
    Uses a PPO RL agent when available; falls back to heuristic rules.
    """

    def __init__(self, model_dir: str = "models"):
        self.model_dir = model_dir
        self._rl_agent = None
        self._env = None
        self._repair_log: List[dict] = []

        if GYM_AVAILABLE:
            self._env = DistributedSystemEnv()

    # ──────────────────────────────────────────
    # Training
    # ──────────────────────────────────────────
    def train(self, total_timesteps: int = 50_000) -> None:
        if not (GYM_AVAILABLE and SB3_AVAILABLE):
            print("[Repair] RL libs unavailable — heuristic mode will be used.")
            return

        print(f"[Repair] Training PPO agent for {total_timesteps} timesteps...")
        self._rl_agent = PPO(
            "MlpPolicy",
            self._env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            verbose=1,
        )
        try:
            from stable_baselines3.common.logger import configure
            self._rl_agent.set_logger(configure("results/ppo", ["stdout", "csv"]))
        except Exception as e:
            print(f"[Repair] Could not set up PPO CSV logging: {e}")
        self._rl_agent.learn(total_timesteps=total_timesteps)
        self._rl_agent.save(f"{self.model_dir}/repair_agent")
        print("[Repair] PPO agent trained and saved.")

    def load(self) -> bool:
        if not SB3_AVAILABLE:
            return False
        import os
        path = f"{self.model_dir}/repair_agent.zip"
        if os.path.exists(path):
            self._rl_agent = PPO.load(path)
            return True
        return False

    # ──────────────────────────────────────────
    # Repair decision
    # ──────────────────────────────────────────
    def decide_action(self, alert: dict) -> str:
        """Select the best repair action for a given fault alert."""
        state = self._alert_to_state(alert)

        if self._rl_agent is not None:
            action_idx, _ = self._rl_agent.predict(state, deterministic=True)
            return REPAIR_ACTIONS[int(action_idx)]
        else:
            return self._heuristic(alert)

    def _heuristic(self, alert: dict) -> str:
        """Rule-based fallback: pick action based on top anomalous feature."""
        feature = alert.get("top_feature", "")
        rules = {
            "cpu_usage":       "restart_container",
            "memory_usage":    "clear_cache",
            "network_latency": "reroute_traffic",
            "error_rate":      "throttle_requests",
            "request_rate":    "scale_replicas",
            "disk_io":         "increase_resources",
            "thread_count":    "scale_replicas",
            "gc_pause_ms":     "clear_cache",
            "connection_pool": "restart_container",
            "response_time_ms":"reroute_traffic",
        }
        return rules.get(feature, "restart_container")

    def _alert_to_state(self, alert: dict) -> np.ndarray:
        """Normalise metric snapshot to RL state vector."""
        snap = alert.get("metric_snapshot", {})
        normal_ranges = {
            "cpu_usage":       (0, 100),
            "memory_usage":    (0, 100),
            "network_latency": (0, 5000),
            "error_rate":      (0, 100),
            "request_rate":    (0, 1000),
            "disk_io":         (0, 500),
            "thread_count":    (0, 500),
            "gc_pause_ms":     (0, 200),
            "connection_pool": (0, 100),
            "response_time_ms":(0, 5000),
        }
        state = []
        from ..utils.data_generator import FEATURE_NAMES
        for feat in FEATURE_NAMES:
            val = snap.get(feat, 0.0)
            lo, hi = normal_ranges.get(feat, (0, 100))
            normalised = (val - lo) / (hi - lo + 1e-9)
            state.append(float(np.clip(normalised, 0.0, 1.0)))
        return np.array(state, dtype=np.float32)

    # ──────────────────────────────────────────
    # Execute repair
    # ──────────────────────────────────────────
    def execute_repair(self, alert: dict) -> dict:
        """
        Decide on and simulate execution of a repair action.
        Returns a repair result record.
        """
        started_at = time.time()
        action = self.decide_action(alert)

        # Simulate repair execution (replace with real K8s API calls in production)
        simulated_success = self._simulate_execution(action, alert)
        completed_at = time.time()

        result = {
            "repair_id": str(uuid.uuid4())[:8],
            "alert_id": alert.get("alert_id"),
            "action": action,
            "action_description": ACTION_DESCRIPTIONS.get(action, ""),
            "started_at": started_at,
            "completed_at": completed_at,
            "duration_seconds": round(completed_at - started_at, 3),
            "success": simulated_success,
            "mode": "rl" if self._rl_agent else "heuristic",
        }
        self._repair_log.append(result)
        return result

    def _simulate_execution(self, action: str, alert: dict) -> bool:
        """Simulate action execution success (replace with K8s calls in prod)."""
        time.sleep(0.05)  # simulate network round-trip
        success_rates = {
            "restart_container":   0.92,
            "scale_replicas":      0.85,
            "reroute_traffic":     0.88,
            "clear_cache":         0.90,
            "rollback_deployment": 0.80,
            "throttle_requests":   0.87,
            "increase_resources":  0.82,
            "isolate_service":     0.78,
        }
        return np.random.random() < success_rates.get(action, 0.80)

    # ──────────────────────────────────────────
    # History
    # ──────────────────────────────────────────
    def get_repair_log(self, n: int = 20) -> List[dict]:
        return self._repair_log[-n:]

    def get_stats(self) -> Dict:
        if not self._repair_log:
            return {}
        success = sum(1 for r in self._repair_log if r["success"])
        durations = [r["duration_seconds"] for r in self._repair_log]
        return {
            "total_repairs": len(self._repair_log),
            "success_rate": round(success / len(self._repair_log), 3),
            "avg_duration_seconds": round(sum(durations) / len(durations), 3),
            "mode": "rl" if self._rl_agent else "heuristic",
        }
