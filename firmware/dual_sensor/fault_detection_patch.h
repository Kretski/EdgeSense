// SPDX-License-Identifier: Apache-2.0
#ifndef FAULT_DETECTION_PATCH_H
#define FAULT_DETECTION_PATCH_H

#include <Arduino.h>

//
// FAULT DETECTION PATCH — two additions, both motivated by real captured
// hardware logs, not hypothetical. Calibration notes below are stated at
// the level actually confirmed; see integration history for exact sessions.
//
// 1. STUCK-AT-ZERO DETECTOR
//    Confirmed in an earlier captured motion-test log: during an extended
//    run, x0_error == x1_gyroY EXACTLY, on every single cycle, for dozens
//    of consecutive rows, while `fault` stayed 0 throughout. x0_error =
//    gyroA - gyroB and x1_gyroY = gyroA, so exact equality is only
//    possible if gyroB == 0.0 exactly every cycle -- the signature of
//    Adafruit_MPU6050::getEvent() returning true on a dead I2C bus and
//    silently handing back zeroed/stale register data instead of
//    reporting failure. A follow-up VCC-disconnect test (нов_2.txt) did
//    not capture a sustained repeat of this pattern (only two isolated,
//    coincidental single-cycle matches during normal motion, not a stuck
//    sensor) -- most likely because that disconnect window fell outside
//    the logged interval, not because the failure mode stopped existing.
//
//    In normal operation, x0_error and x1_gyroY are two independent noisy
//    floats and are essentially never exactly equal to 5 decimal places
//    by chance. So exact equality is already a strong signal after one
//    occurrence; requiring a short run of consecutive occurrences (not
//    just one) guards against a coincidental single-cycle match without
//    meaningfully delaying real detection.
//
// 2. PENALTY-SATURATION ESCALATION
//    Penalty reaching its max value of 1.0 was observed in the captured
//    motion-test log during large/violent movement events, with `fault`
//    staying 0 throughout those events too -- the adaptive penalty
//    mechanism correctly flagged the anomaly internally, but nothing
//    converted "penalty pinned at max" into an explicit fault escalation.
//    This has NOT been specifically confirmed to co-occur with a sensor
//    disconnect event in a captured log (that's a reasonable expectation
//    given the disconnect drives the same EMA/penalty machinery, but
//    treat it as a defensive addition rather than a directly-observed
//    disconnect signature until a log confirms it). CAUTION: this check
//    can false-positive during genuinely violent real motion -- a
//    captured log showed penalty pinned at 1.0 for consecutive cycles
//    during real shaking, which is correct filter behavior, not a fault.
//    PENALTY_SAT_CONSECUTIVE is set high enough to not trigger on the
//    shaking seen so far, but this is the weakest-justified of the three
//    checks here and is the first one to revisit if false positives show
//    up during aggressive legitimate motion.
//
// 3. FROZEN-VALUE DETECTOR (symmetric, per-sensor)
//    The STUCK-AT-ZERO check above only fires when sensor B dies, because
//    it depends on the specific arithmetic coincidence x0_error ==
//    x1_gyroY, which only happens when gyroB == 0 exactly. A real
//    captured log (~22000 rows) showed the mirror case: sensor A froze
//    at a constant value (first 0.00851, then 0.00000) for over 21000
//    consecutive cycles, while x0_error kept varying normally because it
//    was being driven by a still-live sensor B. x0_error != x1_gyroY
//    throughout that entire run, so the stuck-at-zero check never fired
//    even once across the whole log. This addition tracks each sensor's
//    reading independently (x1_gyroY directly for sensor A; gyroY_B is
//    recovered algebraically as x1_gyroY - x0_error for sensor B) and
//    flags a fault if either one repeats to within STUCK_EPSILON for
//    FROZEN_CONSECUTIVE_THRESHOLD consecutive cycles, regardless of what
//    the other sensor or x0_error is doing.
//
// Both additions are ADDITIVE: they set the SAME `fault` variable the
// isfinite() guard already sets, so any code reading `fault` downstream
// needs no changes.

// ---- Tuning constants (see calibration notes above) ----
#define STUCK_CONSECUTIVE_THRESHOLD   5      // consecutive exact x0==x1 matches -> fault
#define STUCK_EPSILON                 1e-6f  // "exact" match tolerance
#define PENALTY_SAT_THRESHOLD         0.999f // treat penalty >= this as "saturated"
#define PENALTY_SAT_CONSECUTIVE       10     // consecutive saturated cycles -> fault
                                             // (10 cycles @ ~5us protect time is negligible
                                             // latency added; tune against your actual
                                             // control loop rate if it differs)
#define FROZEN_CONSECUTIVE_THRESHOLD  5      // consecutive identical readings on EITHER
                                             // sensor (independently) -> fault. Same
                                             // rationale as STUCK_CONSECUTIVE_THRESHOLD:
                                             // a live, noisy sensor essentially never
                                             // repeats to STUCK_EPSILON precision.

// ---- Persistent state (module-level, alongside existing filter state) ----
static uint8_t  stuckMatchCount   = 0;
static uint8_t  penaltySatCount   = 0;
static float    prevX1            = NAN;
static float    prevGyroB         = NAN;
static uint8_t  frozenX1Count     = 0;
static uint8_t  frozenGyroBCount  = 0;

// ---- Call this once per cycle, AFTER computing x0_error, x1_gyroY, and
//      penalty, BEFORE using `fault` downstream. Returns the (possibly
//      newly-set) fault flag; does not clear a fault already set elsewhere
//      (e.g. by the existing isfinite() guard) — it only ever ORs in. ----
static bool checkAdditionalFaults(float x0_error, float x1_gyroY, float penalty, bool faultIn) {
    bool fault = faultIn;

    // --- 1. Stuck-at-zero: x0_error and x1_gyroY are only ever exactly
    //        equal if one sensor's contribution is exactly zero. ---
    if (fabsf(x0_error - x1_gyroY) < STUCK_EPSILON) {
        if (stuckMatchCount < 255) stuckMatchCount++;
    } else {
        stuckMatchCount = 0;
    }
    if (stuckMatchCount >= STUCK_CONSECUTIVE_THRESHOLD) {
        fault = true;
    }

    // --- 2. Penalty saturation held for too long: the filter is
    //        "screaming" but nothing has escalated it to a hard fault. ---
    if (penalty >= PENALTY_SAT_THRESHOLD) {
        if (penaltySatCount < 255) penaltySatCount++;
    } else {
        penaltySatCount = 0;
    }
    if (penaltySatCount >= PENALTY_SAT_CONSECUTIVE) {
        fault = true;
    }

    // --- 3. Frozen-value: catches either sensor freezing on ANY constant
    //        value, independent of what the other sensor is doing. This
    //        is what catches sensor A dying, which check #1 above misses
    //        entirely (confirmed: 21000+ real consecutive rows with
    //        x1_gyroY frozen while x0_error varied normally). ---
    float gyroY_B = x1_gyroY - x0_error;  // recovered algebraically

    if (isfinite(prevX1) && fabsf(x1_gyroY - prevX1) < STUCK_EPSILON) {
        if (frozenX1Count < 255) frozenX1Count++;
    } else {
        frozenX1Count = 0;
    }
    prevX1 = x1_gyroY;

    if (isfinite(prevGyroB) && fabsf(gyroY_B - prevGyroB) < STUCK_EPSILON) {
        if (frozenGyroBCount < 255) frozenGyroBCount++;
    } else {
        frozenGyroBCount = 0;
    }
    prevGyroB = gyroY_B;

    if (frozenX1Count >= FROZEN_CONSECUTIVE_THRESHOLD ||
        frozenGyroBCount >= FROZEN_CONSECUTIVE_THRESHOLD) {
        fault = true;
    }

    return fault;
}

// ---- Call this on a KNOWN-GOOD reading (e.g. right after re-establishing
//      a connection you've manually verified) to clear the sticky counters
//      so a real recovery isn't held hostage by stale counts. Optional --
//      the counters self-clear naturally within STUCK_CONSECUTIVE_THRESHOLD /
//      PENALTY_SAT_CONSECUTIVE / FROZEN_CONSECUTIVE_THRESHOLD cycles of
//      genuinely good data on their own, this just makes that explicit if
//      you want it. ----
static void resetFaultCounters() {
    stuckMatchCount = 0;
    penaltySatCount = 0;
    frozenX1Count = 0;
    frozenGyroBCount = 0;
    prevX1 = NAN;
    prevGyroB = NAN;
}

/*
INTEGRATION EXAMPLE — in your existing loop(), after the block that
computes x0_error, x1_gyroY and calls the MicroSafeRL step():

    float x0_error = gyroY_A - gyroY_B;
    float x1_gyroY = gyroY_A;
    // ... existing isfinite() guard sets `fault` here ...
    // ... existing MicroSafeRL step() computes `penalty` here ...

    fault = checkAdditionalFaults(x0_error, x1_gyroY, penalty, fault);

    // existing CSV print of t_us_discover,t_us_protect,x0_error,x1_gyroY,
    // raw_cmd,safe_action,penalty,fault now reflects both new checks.
*/

#endif // FAULT_DETECTION_PATCH_H
