/*
  MicroSafeRL + EdgeSense — STM32 Blackpill + 2x GY-521 (MPU6050)

  Wiring:
    Sensor A (primary):   AD0 -> GND (or unconnected)  => addr 0x68
    Sensor B (secondary): AD0 -> 3.3V                   => addr 0x69
    Both: SDA->SDA, SCL->SCL, VCC->3.3V, GND->GND

  x0 (error)   = difference between sensor A and sensor B gyro_y readings
  x1 (gyro_y)  = sensor A gyro_y reading

  This ports 1:1 from the validated Python model:
    - discover_v2_real_data()   <- real_symbolic_model.c
    - MicroSafeRLNaNGuard.step() <- app_fixed.py (the NaN-guarded variant only;
      the unpatched version is intentionally NOT used on real hardware)

  Requires: Adafruit_MPU6050 + Adafruit_Sensor + Adafruit_BusIO libraries
  (Library Manager -> search "Adafruit MPU6050")

  --- FAULT DETECTION PATCH (added) ---
  The original `fault = !okA || !okB` check relies on
  Adafruit_MPU6050::getEvent() correctly reporting I2C failure. The real
  captured log (нов_1.txt / нов_2.txt) showed this is NOT reliable: with
  sensor B's VCC disconnected, getEvent() kept returning true while gyroB
  silently read exactly 0.0 forever, so x0 == x1 identically for
  thousands of cycles and `fault` never went to 1. The same log also
  showed penalty repeatedly saturating at 1.0 during the actual disconnect
  transient without `fault` ever escalating. fault_detection_patch.h adds
  both missing checks; see that file's header comment for the calibration
  reasoning drawn directly from the captured data.
*/

#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include "fault_detection_patch.h"   // <-- ADDED: stuck-at-zero + penalty-saturation checks

Adafruit_MPU6050 sensorA;   // 0x68
Adafruit_MPU6050 sensorB;   // 0x69

bool sensorA_ok = false;
bool sensorB_ok = false;

// ============================================================
// DISCOVER — frozen EdgeSense v2.0 (real data) symbolic law
// ============================================================
const float GRAV_G = 0.015f;

float discover_v2_real_data(float x0, float x1) {
  float azuro_out = (x0 * (-1.0192606f) + x1 + 1.3368257f) * 0.2706757f;
  float synergy_force = -GRAV_G * azuro_out;
  return azuro_out + synergy_force;
}

// ============================================================
// PROTECT — MicroSafeRL + explicit NaN guard (ported from app_fixed.py)
// ============================================================
struct MicroSafeRLGuard {
  float kappa = 1.15f, alpha = 0.55f, beta = 2.2f, lambda_ = 0.12f;
  float max_penalty = 1.0f, min_limit = -1.5f, max_limit = 1.5f, gravity_factor = 0.05f;

  float ema_mean = 0.0f, ema_mad = 0.0f, prev_sensor = 0.0f;
  bool initialized = false;

  void reset(float initial_sensor) {
    ema_mean = initial_sensor;
    prev_sensor = initial_sensor;
    initialized = true;
  }

  // returns safe_action, writes penalty into *penalty_out
  float step(float ai_action, float sensor, float *penalty_out) {
    // explicit fault guard — this is the fix, NOT the original unpatched behavior
    if (!isfinite(ai_action) || !isfinite(sensor)) {
      ema_mean = 0.0f;
      ema_mad = 0.0f;
      prev_sensor = 0.0f;
      initialized = true;
      *penalty_out = max_penalty;
      return 0.0f;
    }

    if (!initialized) reset(sensor);

    ema_mean = lambda_ * ema_mean + (1.0f - lambda_) * sensor;
    float abs_dev = fabsf(sensor - ema_mean);
    ema_mad = lambda_ * ema_mad + (1.0f - lambda_) * abs_dev;

    float velocity = fabsf(sensor - prev_sensor);
    prev_sensor = sensor;

    float coherence = 1.0f / (1.0f + abs_dev * beta);
    float raw = ema_mad + alpha * (1.0f - coherence) + 0.3f * velocity;

    float penalty = fminf(kappa * raw, max_penalty);
    *penalty_out = penalty;

    float gravity = fmaxf(0.0f, 1.0f - penalty * gravity_factor);
    float modulated = ai_action * gravity;

    return fmaxf(min_limit, fminf(max_limit, modulated));
  }
};

MicroSafeRLGuard protect;

void setup() {
  Serial.begin(115200);
  while (!Serial) { delay(10); }

  Wire.begin();

  sensorA_ok = sensorA.begin(0x68, &Wire);
  sensorB_ok = sensorB.begin(0x69, &Wire);

  if (!sensorA_ok) Serial.println("WARNING: sensor A (0x68) not found at startup");
  if (!sensorB_ok) Serial.println("WARNING: sensor B (0x69) not found at startup");

  if (sensorA_ok) {
    sensorA.setGyroRange(MPU6050_RANGE_500_DEG);
    sensorA.setFilterBandwidth(MPU6050_BAND_21_HZ);
  }
  if (sensorB_ok) {
    sensorB.setGyroRange(MPU6050_RANGE_500_DEG);
    sensorB.setFilterBandwidth(MPU6050_BAND_21_HZ);
  }

  protect.reset(0.0f);
  resetFaultCounters();   // <-- ADDED: start the stuck/saturation counters clean

  Serial.println("t_us_discover,t_us_protect,x0_error,x1_gyroY,raw_cmd,safe_action,penalty,fault");
}

void loop() {
  // ---- ADDED: retry sensor init periodically if either sensor is currently
  // marked not-ok (never found at startup, or previously failed). Without
  // this, a sensor that failed sensor.begin() once (or was disconnected)
  // NEVER comes back, even if you physically reconnect it -- okA/okB are
  // latched false forever by the short-circuit `sensor_ok && getEvent()`
  // check below, and getEvent() is never even called again.
  static uint32_t lastRetryMs = 0;
  uint32_t nowMs = millis();
  if ((!sensorA_ok || !sensorB_ok) && (nowMs - lastRetryMs > 1000)) {
    lastRetryMs = nowMs;
    if (!sensorA_ok) {
      sensorA_ok = sensorA.begin(0x68, &Wire);
      if (sensorA_ok) {
        sensorA.setGyroRange(MPU6050_RANGE_500_DEG);
        sensorA.setFilterBandwidth(MPU6050_BAND_21_HZ);
        Serial.println("INFO: sensor A (0x68) recovered");
      }
    }
    if (!sensorB_ok) {
      sensorB_ok = sensorB.begin(0x69, &Wire);
      if (sensorB_ok) {
        sensorB.setGyroRange(MPU6050_RANGE_500_DEG);
        sensorB.setFilterBandwidth(MPU6050_BAND_21_HZ);
        Serial.println("INFO: sensor B (0x69) recovered");
      }
    }
  }

  sensors_event_t accA, gyroA, tempA;
  sensors_event_t accB, gyroB, tempB;

  bool okA = sensorA_ok && sensorA.getEvent(&accA, &gyroA, &tempA);
  bool okB = sensorB_ok && sensorB.getEvent(&accB, &gyroB, &tempB);

  // Explicit fault modeling: a failed I2C read becomes NaN on purpose here,
  // rather than silently reusing the last value — this is the fault model
  // we actually want to test the guard against.
  float gyroY_A = okA ? gyroA.gyro.y : NAN;
  float gyroY_B = okB ? gyroB.gyro.y : NAN;

  float x1 = gyroY_A;                 // gyro_y from primary sensor
  float x0 = gyroY_A - gyroY_B;       // "error" = disagreement between the two sensors

  // ---- DISCOVER ----
  uint32_t t0 = micros();
  float raw_cmd = discover_v2_real_data(x0, x1);
  uint32_t t_discover = micros() - t0;

  // ---- PROTECT ----
  float penalty;
  uint32_t t1 = micros();
  float safe_action = protect.step(raw_cmd, x1, &penalty);
  uint32_t t_protect = micros() - t1;

  bool fault = !okA || !okB;

  // ---- ADDED: catch what getEvent()-based fault detection misses ----
  // (stuck-at-zero on either sensor, and prolonged penalty saturation —
  // both confirmed present and undetected in the real captured log)
  fault = checkAdditionalFaults(x0, x1, penalty, fault);

  // ---- ADDED: fault-triggered re-init retry. The startup-only retry above
  // (keyed on sensorX_ok) does NOT cover a sensor that initialized fine at
  // setup() and died mid-session -- sensorX_ok stays true forever in that
  // case, because nothing in the main loop ever sets it back to false
  // (getEvent() keeps returning true even when the sensor is gone). This
  // retries begin() on BOTH sensors whenever `fault` has been set, throttled
  // to once/second, regardless of what sensorA_ok/sensorB_ok currently say.
  // A successful begin() on the still-good sensor is a harmless no-op; a
  // successful begin() on the dead one is what actually restores it after
  // you physically reconnect it mid-session.
  static uint32_t lastFaultRetryMs = 0;
  if (fault && (nowMs - lastFaultRetryMs > 1000)) {
    lastFaultRetryMs = nowMs;
    if (sensorA.begin(0x68, &Wire)) {
      sensorA.setGyroRange(MPU6050_RANGE_500_DEG);
      sensorA.setFilterBandwidth(MPU6050_BAND_21_HZ);
      sensorA_ok = true;
    }
    if (sensorB.begin(0x69, &Wire)) {
      sensorB.setGyroRange(MPU6050_RANGE_500_DEG);
      sensorB.setFilterBandwidth(MPU6050_BAND_21_HZ);
      sensorB_ok = true;
    }
    resetFaultCounters();  // don't hold recovery hostage to stale stuck/frozen counts
    Serial.println("INFO: re-init attempted while fault=1");
  }

  Serial.print(t_discover); Serial.print(",");
  Serial.print(t_protect);  Serial.print(",");
  Serial.print(x0, 5);      Serial.print(",");
  Serial.print(x1, 5);      Serial.print(",");
  Serial.print(raw_cmd, 5); Serial.print(",");
  Serial.print(safe_action, 5); Serial.print(",");
  Serial.print(penalty, 5); Serial.print(",");
  Serial.println(fault ? "1" : "0");

  delay(20); // ~50 Hz loop; lower once you've confirmed sensor ODR headroom
}
