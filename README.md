# Aerial Sentinel — Streamlit Community Cloud

Public Streamlit dashboard for bird/drone object detection, camera input, MQTT telemetry, and operator alerts. It also shows classifier scores when a separate classifier checkpoint is available.

## Contents and visibility

This deployment bundle includes the application source, a YOLO checkpoint (`best.pt`), and evaluation reports. It currently does not include the separate classifier checkpoint referenced by `selected_model.json`; the dashboard detects this and runs YOLO so image and camera analysis still return detections and alerts. Raw datasets and training runs are excluded. Streamlit Community Cloud needs this source repository on GitHub; this deployment is intended to use a public repository and public app URL.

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

The hosted server cannot see a USB camera attached to your computer. Use browser camera capture or a camera stream reachable from the cloud host. MQTT devices need a broker reachable from the public internet with TLS configured. Do not commit broker passwords or API keys. The included SQLite event store is local to one app host; Community Cloud restarts can discard local state, so use an external database if alert history must persist.

Images uploaded to the public app are sent to the cloud host for inference. Do not upload images that contain sensitive information.
