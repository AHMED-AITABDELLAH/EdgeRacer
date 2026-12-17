# IoT Motion Device (`iot_device`)

Smartphone 1 streams 6-axis IMU data (`accelerometer` + `gyroscope`) via **phyphox** over MQTT to Mosquitto, which `iot_device` aligns onto a uniform 100 Hz grid and forwards as `MotionBatchMessage` packets to `edge_node`.

## Start Mosquitto Broker (PowerShell)
```powershell
& "C:\Program Files\mosquitto\mosquitto.exe" -c "iot_device\sensor_client\mosquitto.conf" -v
```

## Record a Labelled Clip
```powershell
python -m iot_device.sensor_client.recorder --label steer_left_hold --duration 10
```

## Update Laptop LAN IP in `edgeracer_motion.phyphox`
```powershell
python -m iot_device.sensor_client.phyphox_setup --update
```

## Stream Live to `edge_node`
```powershell
python -m iot_device.sensor_client.sender
```

## Replay a Recorded Clip to `edge_node`
```powershell
python -m iot_device.sensor_client.sender --replay ml\datasets\raw\real\steer_left_hold_20261210_170632_934523.csv
```

## Live Steering-Wheel Dashboard (Optional Visual Monitor)
```powershell
python -m edge_node.main
python -m edge_node.monitoring.dashboard
```
