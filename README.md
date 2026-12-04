# Aerial Sentinel — Streamlit Community Cloud

Public Streamlit dashboard for bird/drone image classification, YOLO object detection, camera input, MQTT telemetry, and operator alerts.

## Contents and visibility

This deployment bundle includes the application source and the selected ResNet50 and YOLO checkpoints. Raw datasets and training runs are excluded. Streamlit Community Cloud needs this source repository on GitHub; this deployment is intended to use a public repository and public app URL.

See [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) for detailed GitHub and Streamlit Community Cloud steps, plus the optional Streamlit-in-Snowflake path. `snowflake.yml.example` is a configuration template that must be edited for the Snowflake account. The app does not yet persist events into Snowflake.

## Deploy

1. Push this folder as the root of a public GitHub repository.
2. Sign in at https://share.streamlit.io and create an app from that repository.
3. Select branch `main`, entrypoint `app.py`, and Python 3.11 in Advanced settings.
4. Deploy. The dashboard uses CPU inference on Community Cloud.

## Run locally

Use Python 3.11, then install `requirements.txt` and run:

```powershell
python -m pip install --retries 5 --timeout 60 -r requirements.txt
python -m streamlit run app.py
```

## Device and persistence notes

The hosted server cannot see a USB camera attached to your computer. Use browser camera capture or a camera stream reachable from the cloud host. Live camera streams are sampled about every two seconds. Score smoothing can use 1, 3, or 5 frames; live drone alerts require Drone to be the top class in at least 2 of 3 frames. Basic capture checks flag low resolution, poor exposure/contrast, and rapid lighting changes. They help operators review difficult frames but do not make the model more accurate. The model does not learn automatically from camera footage. MQTT devices need a broker reachable from the public internet with TLS configured. Do not commit broker passwords or API keys. The included SQLite event store is local to one app host; Community Cloud restarts can discard local state, so use an external database if alert history must persist.

Scores below the sidebar's **Minimum score for a clear label** setting (75% by default) display as **Needs review**, with the model's leading class and score shown alongside. This is a review cue, not a calibrated confidence estimate, and it does not improve the model's recognition accuracy. Browser-camera captures are single-frame predictions; temporal smoothing applies to connected video streams.

Images uploaded to the public app are sent to the cloud host for inference. Do not upload images that contain sensitive information.

### Configure an MQTT broker on Streamlit Community Cloud

In the app's **Manage app → Settings → Secrets**, add the broker settings below, replacing the example values. Then open **Sensors & IoT** and click **Connect using saved MQTT settings**. Credentials stay in Streamlit's server-side secrets and are not placed in the GitHub repository or browser form.

```toml
[mqtt]
host = "mqtt.example.net"
port = 8883
topic = "aerial/+/telemetry"
username = "your-device-user"
password = "your-broker-password"
tls = true
```

For local development, the same table can go in `.streamlit/secrets.toml`; that path is ignored by Git. Use a broker that the cloud host can reach over the public internet. The simulator remains available when no broker is configured.

The root `packages.txt` installs the Linux `libgl1` and `libglib2.0-0` system dependencies required by OpenCV/YOLO on Streamlit Community Cloud.

