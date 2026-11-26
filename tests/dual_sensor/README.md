# EdgeSense Dual-Sensor Fault Detection

## Overview

Experimental dual-gyroscope fault detection and runtime protection
implementation using STM32F401 and two MPU6050 sensors.

## Architecture

- EdgeSense: sensor-data processing and anomaly monitoring.
- MicroSafeRL: adaptive runtime action protection.
- Fault Detection Patch: stuck-value, frozen-value and penalty
  saturation checks.
- Recovery: sensor reinitialization attempts.

## Hardware

- STM32F401CCU6
- MPU6050 sensor A: I2C address 0x68
- MPU6050 sensor B: I2C address 0x69

## Host-side tests

The Python test harness evaluates seven synthetic scenarios:
normal operation, violent motion, frozen sensor A, frozen sensor B,
stuck-zero sensor B, and invalid data for either sensor.

## Validation limitations

Python tests use synthetic signals. They do not prove physical I2C
disconnect recovery, real-time hardware performance, or safety
certification.

Physical fault-injection and recovery tests remain necessary.
