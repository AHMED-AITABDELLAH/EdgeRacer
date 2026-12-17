# EdgeRacer Communication Protocol

All runtime messages are compact UTF-8 JSON objects carrying a monotonic `sequence` number and `timestamp` (epoch seconds) so receivers can detect stale or out-of-order packets.

## 1. `iot_device` -> `edge_node` (`MotionBatchMessage`)
Transport: UDP JSON (default `127.0.0.1:5555`) or MQTT bridge from phyphox (`edgeracer/motion/raw`).

```json
{
  "type": "motion_batch",
  "device_id": "motion-phone",
  "sequence": 42,
  "timestamp": 1790000000.125,
  "samples": [
    {
      "t": 1.01,
      "gyro_x": 0.01,
      "gyro_y": -0.02,
      "gyro_z": 0.35,
      "accel_x": 9.41,
      "accel_y": -2.10,
      "accel_z": -2.20
    }
  ]
}
```

## 2. `camera_device` -> `edge_node` (`VisionEventMessage`) *(deferred)*
Transport: UDP JSON (default `127.0.0.1:5557`).

```json
{
  "type": "vision_event",
  "device_id": "camera-phone",
  "sequence": 12,
  "timestamp": 1790000000.200,
  "gesture": "OPEN_PALM",
  "confidence": 0.94,
  "player_present": true
}
```

## 3. `edge_node` -> `destination` (`ControlStateMessage`)
Transport: UDP JSON (default `127.0.0.1:5556`).

```json
{
  "type": "control_state",
  "sequence": 105,
  "timestamp": 1790000000.210,
  "controller_active": true,
  "steering": -0.62,
  "longitudinal": 0.85,
  "nitro": false,
  "drift": false,
  "reason": "ok"
}
```

### Safety Rules
- If `controller_active` is `false`, `destination` must release all held keys immediately.
- If `destination` receives no valid `ControlStateMessage` within `STALE_CONTROL_TIMEOUT_S` (0.50 s), it must release all held keys.
- Out-of-order packets (`sequence <= last_sequence`) are ignored.
