#!/usr/bin/env python3
"""
Host-side simulation tests for the MicroSafeRL + EdgeSense dual-gyro logic.

IMPORTANT:
- This is a Python port/simulation of the supplied Arduino logic.
- It can test logical behavior on synthetic signals.
- It does NOT measure STM32 latency/RAM/Flash and cannot prove real I2C recovery.
- No third-party packages are required. Run: python test_microsafe_edgesense.py
"""

import csv
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path

# Keep these aligned with fault_detection_patch.h
STUCK_CONSECUTIVE_THRESHOLD = 5
STUCK_EPSILON = 1e-6
PENALTY_SAT_THRESHOLD = 0.999
PENALTY_SAT_CONSECUTIVE = 10
FROZEN_CONSECUTIVE_THRESHOLD = 5

GRAV_G = 0.015


def discover_v2_real_data(x0: float, x1: float) -> float:
    azuro_out = (x0 * (-1.0192606) + x1 + 1.3368257) * 0.2706757
    synergy_force = -GRAV_G * azuro_out
    return azuro_out + synergy_force


@dataclass
class Protect:
    kappa: float = 1.15
    alpha: float = 0.55
    beta: float = 2.2
    lambda_: float = 0.12
    max_penalty: float = 1.0
    min_limit: float = -1.5
    max_limit: float = 1.5
    gravity_factor: float = 0.05
    ema_mean: float = 0.0
    ema_mad: float = 0.0
    prev_sensor: float = 0.0
    initialized: bool = False

    def reset(self, initial_sensor: float) -> None:
        self.ema_mean = initial_sensor
        self.prev_sensor = initial_sensor
        self.initialized = True

    def step(self, ai_action: float, sensor: float):
        if not math.isfinite(ai_action) or not math.isfinite(sensor):
            self.ema_mean = 0.0
            self.ema_mad = 0.0
            self.prev_sensor = 0.0
            self.initialized = True
            return 0.0, self.max_penalty

        if not self.initialized:
            self.reset(sensor)

        self.ema_mean = self.lambda_ * self.ema_mean + (1.0 - self.lambda_) * sensor
        abs_dev = abs(sensor - self.ema_mean)
        self.ema_mad = self.lambda_ * self.ema_mad + (1.0 - self.lambda_) * abs_dev
        velocity = abs(sensor - self.prev_sensor)
        self.prev_sensor = sensor

        coherence = 1.0 / (1.0 + abs_dev * self.beta)
        raw = self.ema_mad + self.alpha * (1.0 - coherence) + 0.3 * velocity
        penalty = min(self.kappa * raw, self.max_penalty)
        gravity = max(0.0, 1.0 - penalty * self.gravity_factor)
        modulated = ai_action * gravity
        safe_action = max(self.min_limit, min(self.max_limit, modulated))
        return safe_action, penalty


class FaultChecks:
    def __init__(self):
        self.stuck_match_count = 0
        self.penalty_sat_count = 0
        self.prev_x1 = math.nan
        self.prev_gyro_b = math.nan
        self.frozen_x1_count = 0
        self.frozen_gyro_b_count = 0

    def reset(self):
        self.__init__()

    def step(self, x0: float, x1: float, penalty: float, fault_in: bool) -> bool:
        fault = fault_in

        if abs(x0 - x1) < STUCK_EPSILON:
            self.stuck_match_count = min(255, self.stuck_match_count + 1)
        else:
            self.stuck_match_count = 0
        if self.stuck_match_count >= STUCK_CONSECUTIVE_THRESHOLD:
            fault = True

        if penalty >= PENALTY_SAT_THRESHOLD:
            self.penalty_sat_count = min(255, self.penalty_sat_count + 1)
        else:
            self.penalty_sat_count = 0
        if self.penalty_sat_count >= PENALTY_SAT_CONSECUTIVE:
            fault = True

        gyro_b = x1 - x0

        if math.isfinite(self.prev_x1) and abs(x1 - self.prev_x1) < STUCK_EPSILON:
            self.frozen_x1_count = min(255, self.frozen_x1_count + 1)
        else:
            self.frozen_x1_count = 0
        self.prev_x1 = x1

        if math.isfinite(self.prev_gyro_b) and abs(gyro_b - self.prev_gyro_b) < STUCK_EPSILON:
            self.frozen_gyro_b_count = min(255, self.frozen_gyro_b_count + 1)
        else:
            self.frozen_gyro_b_count = 0
        self.prev_gyro_b = gyro_b

        if (self.frozen_x1_count >= FROZEN_CONSECUTIVE_THRESHOLD or
                self.frozen_gyro_b_count >= FROZEN_CONSECUTIVE_THRESHOLD):
            fault = True
        return fault


def make_signal(scenario: str, i: int, rng: random.Random):
    """Return (gyroA, gyroB, base_fault) for one simulated sample."""
    t = i * 0.02  # nominal 50 Hz
    a = 0.30 * math.sin(2 * math.pi * 0.7 * t) + rng.gauss(0, 0.003)
    b = 0.29 * math.sin(2 * math.pi * 0.7 * t + 0.025) + rng.gauss(0, 0.003)

    if scenario == "normal":
        return a, b, False
    if scenario == "violent_motion":
        # A burst of real motion, deliberately large but finite.
        burst = 2.0 if 100 <= i < 125 else 0.0
        return a + burst * math.sin(i * 1.7), b + burst * math.sin(i * 1.7 + 0.1), False
    if scenario == "freeze_A":
        if i >= 100:
            a = 0.00851
        return a, b, False
    if scenario == "freeze_B":
        if i >= 100:
            b = 0.0
        return a, b, False
    if scenario == "stuck_zero_B":
        if i >= 100:
            b = 0.0
        return a, b, False
    if scenario == "disconnect_A":
        if i >= 100:
            return math.nan, b, True
        return a, b, False
    if scenario == "disconnect_B":
        if i >= 100:
            return a, math.nan, True
        return a, b, False
    raise ValueError(scenario)


def run_scenario(scenario: str, cycles: int = 300, seed: int = 20261027):
    rng = random.Random(seed)
    protect = Protect()
    checks = FaultChecks()
    rows = []
    first_fault = None
    false_alarms = 0
    finite_actions = True
    action_in_bounds = True
    penalty_saturated_cycles = 0

    for i in range(cycles):
        a, b, base_fault = make_signal(scenario, i, rng)
        x1 = a
        x0 = a - b

        raw_cmd = discover_v2_real_data(x0, x1)
        safe_action, penalty = protect.step(raw_cmd, x1)
        fault = checks.step(x0, x1, penalty, base_fault)

        if penalty >= PENALTY_SAT_THRESHOLD:
            penalty_saturated_cycles += 1
        if fault and first_fault is None:
            first_fault = i
        if scenario in ("normal", "violent_motion") and fault:
            false_alarms += 1
        if not math.isfinite(safe_action):
            finite_actions = False
        if safe_action < protect.min_limit - 1e-12 or safe_action > protect.max_limit + 1e-12:
            action_in_bounds = False

        rows.append({
            "scenario": scenario,
            "cycle": i,
            "time_s": round(i * 0.02, 4),
            "gyroA": a,
            "gyroB": b,
            "x0_error": x0,
            "x1_gyroY": x1,
            "raw_cmd": raw_cmd,
            "safe_action": safe_action,
            "penalty": penalty,
            "fault": int(fault),
        })

    injection_cycle = 100 if scenario not in ("normal", "violent_motion") else None
    detection_cycles = (first_fault - injection_cycle) if first_fault is not None and injection_cycle is not None else None
    summary = {
        "scenario": scenario,
        "cycles": cycles,
        "fault_first_cycle": first_fault,
        "injection_cycle": injection_cycle,
        "detection_cycles_after_injection": detection_cycles,
        "false_alarm_cycles": false_alarms,
        "penalty_saturated_cycles": penalty_saturated_cycles,
        "safe_action_finite": finite_actions,
        "safe_action_within_limits": action_in_bounds,
        "fault_at_end": rows[-1]["fault"],
    }
    return rows, summary


def main():
    scenarios = [
        "normal",
        "violent_motion",
        "freeze_A",
        "freeze_B",
        "stuck_zero_B",
        "disconnect_A",
        "disconnect_B",
    ]
    all_rows = []
    summaries = []
    for scenario in scenarios:
        rows, summary = run_scenario(scenario)
        all_rows.extend(rows)
        summaries.append(summary)

    out_dir = Path(__file__).resolve().parent
    csv_path = out_dir / "microsafe_test_samples.csv"
    summary_path = out_dir / "microsafe_test_summary.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    print("MicroSafeRL + EdgeSense — synthetic host-side test")
    print("Nominal rate: 50 Hz; fault injection begins at cycle 100 for fault scenarios.")
    print("These are simulation results, not hardware benchmark measurements.\n")
    print(f"{'SCENARIO':<17} {'FIRST FAULT':>11} {'DETECT ΔCYCLES':>15} {'FALSE ALARMS':>13} {'PENALTY=1 CYCLES':>17} {'ACTION OK':>10}")
    print("-" * 91)
    for s in summaries:
        det = "-" if s["detection_cycles_after_injection"] is None else str(s["detection_cycles_after_injection"])
        print(f"{s['scenario']:<17} {str(s['fault_first_cycle']):>11} {det:>15} {s['false_alarm_cycles']:>13} {s['penalty_saturated_cycles']:>17} {str(s['safe_action_finite'] and s['safe_action_within_limits']):>10}")

    # Basic assertions: safety action must remain finite and bounded in all scenarios.
    assert all(s["safe_action_finite"] and s["safe_action_within_limits"] for s in summaries), \
        "A safety action became non-finite or escaped configured limits."
    # Injected NaN/disconnect should be escalated immediately through base fault.
    for name in ("disconnect_A", "disconnect_B"):
        s = next(x for x in summaries if x["scenario"] == name)
        assert s["fault_first_cycle"] == 100, f"{name} was not escalated at injection cycle."
    # Both frozen sensor scenarios should eventually be detected.
    for name in ("freeze_A", "freeze_B"):
        s = next(x for x in summaries if x["scenario"] == name)
        assert s["fault_first_cycle"] is not None, f"{name} was not detected."
    print("\nPASS: basic logic assertions passed.")
    print(f"Detailed samples: {csv_path.name}")
    print(f"Summary table:    {summary_path.name}")
    print("Reminder: simulation does not validate physical I2C disconnect behavior or MCU recovery.")

if __name__ == "__main__":
    main()
