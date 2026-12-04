from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from bird_drone.alerts import (
    flatten_numeric_values,
    parse_sensor_rules,
    sensor_alerts,
    utc_now,
    vision_alert,
)
from bird_drone.devices.camera import CameraStream
from bird_drone.devices.mqtt import MqttTelemetrySubscriber, parse_telemetry
from bird_drone.event_store import EventStore
from bird_drone.inference import load_classifier, predict_image
from bird_drone.live_monitor import analyze_frame_quality, smooth_class_scores, update_drone_votes

EVENT_STORE = EventStore(ROOT / "runtime" / "aerial_sentinel_events.sqlite3")


st.set_page_config(
    page_title="Aerial Sentinel | Bird & Drone",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
      .block-container { max-width: 1360px; padding-top: 1.6rem; }
      .hero { padding: 1.7rem 2rem; border: 1px solid #243541; border-radius: 22px;
        background: radial-gradient(circle at 90% 15%, #164b4b 0, #10212a 32%, #101922 78%); }
      .eyebrow { color: #83e1ce; text-transform: uppercase; letter-spacing: .15em;
        font-size: .76rem; font-weight: 700; }
      .hero h1 { margin: .5rem 0 .65rem; font-size: 2.45rem; letter-spacing: -.04em; }
      .hero p { color: #b4c3ca; max-width: 850px; font-size: 1.02rem; }
      div[data-testid="stMetric"] { background: #111b24; border: 1px solid #243541;
        border-radius: 15px; padding: .85rem; }
      .small-muted { color: #93a5ae; font-size: .88rem; }
    </style>
    <div class="hero">
      <div class="eyebrow">AI · computer vision · IoT monitoring</div>
      <h1>Aerial Sentinel</h1>
      <p>Review bird/drone classifications, camera detections, device telemetry, and operator alerts from one dashboard.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def init_session_state() -> None:
    defaults = {
        "alerts": [],
        "alert_last_seen": {},
        "last_prediction": None,
        "last_sensor_payload": None,
        "latest_sensor_values": {},
        "mqtt_subscriber": None,
        "camera_stream": None,
        "camera_active": False,
        "live_score_history": [],
        "live_class_history": [],
        "live_brightness_history": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "alerts_loaded" not in st.session_state:
        st.session_state.alerts_loaded = True
    st.session_state.alerts = EVENT_STORE.recent(200)


init_session_state()


def mqtt_config_from_secrets() -> tuple[dict[str, object] | None, str | None]:
    """Read optional MQTT settings from Streamlit's server-side secrets store."""
    try:
        config = st.secrets.get("mqtt")
    except Exception:
        config = None
    if config is None:
        return None, None
    if not isinstance(config, Mapping):
        return None, "The [mqtt] Streamlit secrets value must be a TOML table."

    host = str(config.get("host", "")).strip()
    if not host:
        return None, None
    try:
        port = int(config.get("port", 8883))
    except (TypeError, ValueError):
        return None, "The [mqtt] port in Streamlit secrets must be an integer."
    if not 1 <= port <= 65535:
        return None, "The [mqtt] port in Streamlit secrets must be between 1 and 65535."

    topic = str(config.get("topic", "aerial/+/telemetry")).strip()
    if not topic:
        return None, "The [mqtt] topic in Streamlit secrets cannot be empty."
    return {
        "host": host,
        "port": port,
        "topic": topic,
        "username": str(config.get("username", "")),
        "password": str(config.get("password", "")),
        "use_tls": bool(config.get("tls", True)),
    }, None


def connect_mqtt_from_config(config: Mapping[str, object]) -> MqttTelemetrySubscriber:
    subscriber = MqttTelemetrySubscriber()
    subscriber.connect(
        str(config["host"]),
        int(config["port"]),
        str(config["topic"]),
        str(config.get("username", "")),
        str(config.get("password", "")),
        bool(config.get("use_tls", True)),
    )
    return subscriber


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def classifier_path() -> Path | None:
    configured = os.environ.get("BIRD_DRONE_MODEL")
    if configured:
        path = Path(configured).expanduser()
        if not path.is_absolute():
            path = ROOT / path
        return path.resolve() if path.is_file() else None

    selected = read_json(ROOT / "artifacts" / "classification" / "selected_model.json")
    if not selected:
        selected = read_json(ROOT / "selected_model.json")
    candidate_value = selected.get("checkpoint")
    if candidate_value:
        candidate = Path(str(candidate_value))
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        if candidate.is_file():
            return candidate.resolve()

    comparisons = (
        ROOT / "artifacts" / "classification" / "model_comparison.csv",
        ROOT / "model_comparison.csv",
    )
    for comparison in comparisons:
        if not comparison.is_file():
            continue
        try:
            import pandas as pd

            rows = pd.read_csv(comparison)
            if not rows.empty:
                candidate = Path(str(rows.iloc[0]["checkpoint"]).replace("\\", "/"))
                if not candidate.is_absolute():
                    candidate = ROOT / candidate
                if candidate.is_file():
                    return candidate.resolve()
        except Exception:
            pass

    baseline = ROOT / "artifacts" / "classification" / "custom_cnn" / "best.pt"
    return baseline.resolve() if baseline.is_file() else None


def detector_path() -> Path | None:
    candidates = (
        ROOT / "artifacts" / "yolo" / "bird_drone" / "weights" / "best.pt",
        ROOT / "best.pt",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


@st.cache_resource(show_spinner="Loading classifier…")
def cached_classifier(path: str, modified: int):
    del modified
    return load_classifier(path)


@st.cache_resource(show_spinner="Loading detector…")
def cached_detector(path: str, modified: int):
    del modified
    from ultralytics import YOLO

    return YOLO(path)


def append_alert(event: dict, cooldown_seconds: float = 30.0) -> None:
    category = str(event.get("category", "general"))
    source = str(event.get("source", "unknown"))
    discriminator = str(event.get("field") or event.get("label") or event.get("message", ""))
    key = f"{category}|{source}|{discriminator}"
    now = time.monotonic()
    previous = st.session_state.alert_last_seen.get(key, 0.0)
    if now - previous < cooldown_seconds:
        return
    st.session_state.alert_last_seen[key] = now
    if len(st.session_state.alert_last_seen) > 500:
        for old_key in list(st.session_state.alert_last_seen)[:100]:
            st.session_state.alert_last_seen.pop(old_key, None)
    stored = dict(event)
    stored.setdefault("created_at", utc_now())
    stored.setdefault("severity", "info")
    stored.setdefault("source", "unknown")
    stored.setdefault("category", "general")
    st.session_state.alerts.insert(0, stored)
    del st.session_state.alerts[200:]
    try:
        EVENT_STORE.add(stored)
    except Exception as error:
        st.warning(f"Alert displayed but could not be saved to the local event database: {error}")


def model_summary() -> tuple[dict, dict, str]:
    selected = read_json(ROOT / "artifacts" / "classification" / "selected_model.json")
    if not selected:
        selected = read_json(ROOT / "selected_model.json")
    model_name = str(selected.get("selected_model", "Classifier")).replace("_", " ").title()
    test = selected.get("test_metrics", {})
    if not test and selected.get("test_report"):
        report_path = ROOT / str(selected["test_report"])
        report = read_json(report_path)
        test = report.get("metrics", report.get("test_metrics", {}))
    detector_report = read_json(ROOT / "artifacts" / "yolo" / "bird_drone" / "evaluation_metrics.json")
    if not detector_report:
        detector_report = read_json(ROOT / "evaluation_metrics.json")
    detector_test = detector_report.get("test", {})
    if "overall" in detector_test:
        detector_test = detector_test["overall"]
    map50 = detector_test.get("metrics/mAP50(B)", detector_test.get("mAP50"))
    map5095 = detector_test.get("metrics/mAP50-95(B)", detector_test.get("mAP50-95"))
    detector = {"map50": map50, "map5095": map5095}
    return test if isinstance(test, dict) else {}, detector, model_name


def show_alert_list(events: list[dict], limit: int = 8) -> None:
    if not events:
        st.caption("No alerts have been recorded yet.")
        return
    icons = {"critical": "🔴", "warning": "🟠", "info": "🔵"}
    for event in events[:limit]:
        severity = str(event.get("severity", "info")).lower()
        st.markdown(f"{icons.get(severity, '🔵')} **{severity.upper()} · {event.get('category', 'event')}**")
        st.text(str(event.get("message", ""))[:1000])
        st.caption(f"{event.get('created_at', '')} · {event.get('source', '')}")
        st.divider()


def show_latest_sensor_reading() -> None:
    latest_sensor = st.session_state.last_sensor_payload
    if not latest_sensor:
        return
    st.caption(f"Latest message · {latest_sensor['topic']} · {latest_sensor['received_at']}")
    values = st.session_state.latest_sensor_values
    numeric_values = list(values.items())[:6]
    if numeric_values:
        metric_cols = st.columns(min(len(numeric_values), 6))
        for col, (key, value) in zip(metric_cols, numeric_values):
            col.metric(key, f"{value:g}")
    else:
        st.caption("No numeric sensor readings were present in the latest message.")
    with st.expander("Full latest payload"):
        st.json(latest_sensor["payload"])


def run_detector_inference(
    image: Image.Image,
    source: str,
    detector_threshold: float,
) -> tuple[int, float] | None:
    checkpoint = detector_path()
    if checkpoint is None:
        st.error("No YOLO detector weights were found in this deployment.")
        return None
    try:
        detector = cached_detector(str(checkpoint), checkpoint.stat().st_mtime_ns)
        started = time.perf_counter()
        detections = detector.predict(image, conf=detector_threshold, verbose=False)[0]
        elapsed_ms = (time.perf_counter() - started) * 1000
        rendered = detections.plot()
        st.image(rendered[:, :, ::-1].copy(), caption="YOLOv8 detections", use_container_width=True)
        boxes = detections.boxes
        count = len(boxes) if boxes is not None else 0
        st.metric("Detected objects", count)
        rows = []
        if boxes is not None and count:
            names = detections.names
            for box in boxes[:50]:
                class_id = int(box.cls.item())
                class_name = str(names.get(class_id, class_id))
                score = float(box.conf.item())
                rows.append(
                    {
                        "object": class_name,
                        "score": score,
                        "x1": float(box.xyxy[0][0].item()),
                        "y1": float(box.xyxy[0][1].item()),
                        "x2": float(box.xyxy[0][2].item()),
                        "y2": float(box.xyxy[0][3].item()),
                    }
                )
                if class_name.casefold() == "drone":
                    append_alert(
                        {
                            "created_at": utc_now(),
                            "severity": "warning",
                            "category": "detection",
                            "source": source,
                            "label": "drone",
                            "score": score,
                            "message": f"YOLO detected a drone-like object ({score:.1%} model score); human review recommended.",
                        }
                    )
        if rows:
            import pandas as pd

            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        return count, elapsed_ms
    except ImportError as error:
        st.error(
            "YOLO weights are present, but Ultralytics could not be imported. "
            f"Import error: {type(error).__name__}: {error}. "
            "Ultralytics is already listed in requirements.txt; check the app logs and "
            "reboot the app after dependency installation."
        )
    except Exception as error:
        st.error(f"YOLO detection could not run: {error}")
    return None


def record_detector_summary(result: tuple[int, float] | None, source: str) -> None:
    if result is None:
        return
    count, elapsed_ms = result
    st.session_state.last_prediction = {
        "label": "YOLO detector",
        "detail": f"{count} object{'s' if count != 1 else ''} detected",
        "source": source,
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_ms": elapsed_ms,
    }


def run_image_inference(
    image: Image.Image,
    source: str,
    alert_threshold: float,
    run_detector: bool,
    detector_threshold: float,
    live_monitor: bool = False,
    smoothing_window: int = 3,
    review_threshold: float = 0.75,
) -> None:
    checkpoint = classifier_path()
    if checkpoint is None:
        st.warning("Classifier weights are not bundled with this deployment; running the available YOLO detector instead.")
        record_detector_summary(run_detector_inference(image, source, detector_threshold), source)
        return
    try:
        model, metadata, transform, device = cached_classifier(
            str(checkpoint), checkpoint.stat().st_mtime_ns
        )
        started = time.perf_counter()
        raw_scores = predict_image(model, metadata, transform, device, image)
    except Exception as error:
        st.warning(f"Classifier could not run ({error}); trying the YOLO detector instead.")
        record_detector_summary(run_detector_inference(image, source, detector_threshold), source)
        return
    elapsed_ms = (time.perf_counter() - started) * 1000
    raw_predicted = max(raw_scores, key=raw_scores.get)
    raw_confidence = raw_scores[raw_predicted]
    quality = None
    confirmed_drone = False
    drone_votes = 0
    vote_count = 0
    scores = raw_scores
    if live_monitor:
        frames, scores = smooth_class_scores(
            st.session_state.live_score_history, raw_scores, smoothing_window
        )
        st.session_state.live_score_history = frames
        votes, drone_votes = update_drone_votes(
            st.session_state.live_class_history, raw_predicted
        )
        st.session_state.live_class_history = votes
        vote_count = len(votes)
        confirmed_drone = vote_count >= 3 and drone_votes >= 2
        quality = analyze_frame_quality(image)
        brightness_history = st.session_state.live_brightness_history
        if brightness_history and abs(quality["brightness"] - brightness_history[-1]) >= 45:
            quality["flags"].append("rapid lighting change")
        brightness_history.append(quality["brightness"])
        st.session_state.live_brightness_history = brightness_history[-5:]

    predicted = max(scores, key=scores.get)
    confidence = scores[predicted]
    needs_review = confidence < review_threshold
    display_label = "Needs review" if needs_review else predicted
    display_detail = (
        f"Leans {predicted} · {confidence:.1%} model score"
        if needs_review
        else f"{confidence:.1%} model score"
    )
    st.session_state.last_prediction = {
        "label": display_label,
        "model_label": predicted,
        "score": confidence,
        "source": source,
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_ms": elapsed_ms,
        "raw_label": raw_predicted,
        "raw_score": raw_confidence,
        "live_confirmed": confirmed_drone,
    }

    warning = None
    if live_monitor:
        drone_score = scores.get("Drone", 0.0)
        if confirmed_drone and drone_score >= alert_threshold:
            warning = vision_alert("Drone", drone_score, alert_threshold, source)
    else:
        warning = vision_alert(predicted, confidence, alert_threshold, source)
    if warning:
        append_alert(warning)
    elif needs_review:
        append_alert(
            {
                "created_at": utc_now(),
                "severity": "info",
                "category": "vision",
                "source": source,
                "label": predicted,
                "score": confidence,
                "message": f"Needs review: model leans {predicted.lower()} ({confidence:.1%}); check the image manually.",
            }
        )

    prediction_col, scores_col, details_col = st.columns([1.05, 1.05, 0.9])
    prediction_col.metric("Classification", display_label, display_detail)
    scores_col.markdown("**Class scores**")
    for label, score in scores.items():
        scores_col.write(f"{label} · {score:.1%}")
        scores_col.progress(max(0.0, min(float(score), 1.0)))
    details_col.metric("Inference time", f"{elapsed_ms:.0f} ms")
    details_col.metric("Device", str(device).upper())
    if live_monitor:
        details_col.metric("Drone votes", f"{drone_votes}/{vote_count}", "2 of 3 frames to confirm")
        st.caption(
            f"Current frame: {raw_predicted} · {raw_confidence:.1%} raw score. "
            f"Displayed scores average the last {len(st.session_state.live_score_history)} frame(s)."
        )
        if quality:
            quality_cols = st.columns(3)
            quality_cols[0].metric("Frame size", f"{quality['width']} × {quality['height']}")
            quality_cols[1].metric("Brightness", f"{quality['brightness']:.0f}/255")
            quality_cols[2].metric("Contrast", f"{quality['contrast']:.0f}")
            if quality["flags"]:
                quality_text = ", ".join(dict.fromkeys(quality["flags"]))
                st.warning(f"Capture check: {quality_text}. Treat this frame’s model score cautiously.")
                append_alert(
                    {
                        "severity": "info",
                        "category": "camera_quality",
                        "source": source,
                        "field": "capture_quality",
                        "message": f"Camera capture may be difficult to classify: {quality_text}.",
                    }
                )
            else:
                st.caption("No obvious exposure or contrast issue detected by the basic capture check.")
        if not confirmed_drone:
            st.info("Drone signal is not confirmed yet; confirmation requires Drone as the top class in 2 of 3 frames.")
    if needs_review:
        st.warning(f"Needs review: the model leans {predicted} ({confidence:.1%}). Verify the image manually.")
    elif predicted.casefold() == "drone":
        st.warning("Drone alert raised. Confirm the image and local conditions with an operator.")
    st.caption("Scores are model outputs, not calibrated probabilities or a guarantee of correctness.")

    if not run_detector:
        return
    run_detector_inference(image, source, detector_threshold)


with st.sidebar:
    st.markdown("### System status")
    selected_checkpoint = classifier_path()
    detector_weights = detector_path()
    if selected_checkpoint:
        st.success(f"Classifier ready · {selected_checkpoint.parent.name}")
    elif detector_weights:
        st.warning("Classifier checkpoint missing · YOLO detection is available")
    else:
        st.error("No vision model weights found")
    st.caption(
        "YOLO detector weights ready · import checked on first detection"
        if detector_weights
        else "YOLO detector weights unavailable"
    )
    alert_threshold = st.slider(
        "Alert score threshold",
        min_value=0.50,
        max_value=0.99,
        value=0.80,
        step=0.01,
        help="Drone-like predictions above this model score appear in the alert feed. This is not a calibrated probability.",
    )
    review_threshold = st.slider(
        "Minimum score for a clear label",
        min_value=0.50,
        max_value=0.99,
        value=0.75,
        step=0.01,
        help="Below this model score, the dashboard shows Needs review and the class it leans toward. Scores are not calibrated probabilities.",
    )
    detector_threshold = st.slider(
        "YOLO confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.35,
        step=0.05,
        help="Lower values show more detections and may include more false positives.",
    )
    st.markdown("### Sensor alert rules")
    rules_path = ROOT / "configs" / "sensor_alert_rules.json"
    default_rules = rules_path.read_text(encoding="utf-8") if rules_path.is_file() else '{"temperature_c":{"max":60},"battery_pct":{"min":20}}'
    rules_text = st.text_area(
        "JSON bounds",
        value=default_rules,
        height=125,
        help="Rules match numeric fields in MQTT JSON messages. Use the field name or dotted path.",
    )
    try:
        sensor_rules = parse_sensor_rules(rules_text)
    except (json.JSONDecodeError, ValueError) as error:
        sensor_rules = {}
        st.error(f"Invalid sensor rules: {error}")
    page = st.radio(
        "Dashboard",
        ["Overview", "Analyze image", "Live camera", "Sensors & IoT", "Alerts"],
        label_visibility="collapsed",
    )
    if page != "Live camera" and st.session_state.camera_stream is not None:
        st.session_state.camera_stream.disconnect()
        st.session_state.camera_stream = None
        st.session_state.camera_active = False
        st.session_state.live_score_history = []
        st.session_state.live_class_history = []
        st.session_state.live_brightness_history = []
    st.divider()
    st.caption("Research prototype · Keep an operator in the loop.")


test_metrics, detector_metrics, model_name = model_summary()
if not classifier_path() and detector_path():
    model_name = "YOLO detector fallback"
latest = st.session_state.last_prediction
mqtt_subscriber: MqttTelemetrySubscriber | None = st.session_state.mqtt_subscriber
camera_stream: CameraStream | None = st.session_state.camera_stream
alert_count = sum(event.get("severity") in {"critical", "warning"} for event in st.session_state.alerts)
status_cols = st.columns(4)
vision_status = "Classifier ready" if selected_checkpoint else "YOLO detector ready" if detector_path() else "Missing"
status_cols[0].metric("Vision model", vision_status, model_name)
status_cols[1].metric("Camera", "Connected" if st.session_state.camera_active else "Idle")
status_cols[2].metric("Sensor broker", "Connected" if mqtt_subscriber and mqtt_subscriber.connected else "Offline")
status_cols[3].metric("Recent alerts", alert_count)
st.write("")


if page == "Overview":
    accuracy = test_metrics.get("accuracy")
    macro_f1 = test_metrics.get("f1_macro", test_metrics.get("macro_f1"))
    if not classifier_path():
        accuracy = macro_f1 = None
    metric_cols = st.columns(4)
    metric_cols[0].metric("Classifier test accuracy", f"{accuracy:.1%}" if isinstance(accuracy, (int, float)) else "—")
    metric_cols[1].metric("Classifier test macro F1", f"{macro_f1:.3f}" if isinstance(macro_f1, (int, float)) else "—")
    metric_cols[2].metric("YOLO test mAP50", f"{detector_metrics['map50']:.3f}" if isinstance(detector_metrics.get("map50"), (int, float)) else "—")
    metric_cols[3].metric("YOLO test mAP50–95", f"{detector_metrics['map5095']:.3f}" if isinstance(detector_metrics.get("map5095"), (int, float)) else "—")

    if latest:
        st.subheader("Latest image output")
        cols = st.columns(4)
        prediction_detail = latest.get("detail")
        if prediction_detail is None:
            if latest["label"] == "Needs review":
                prediction_detail = f"Leans {latest.get('model_label', 'unknown')} · {latest['score']:.1%} model score"
            else:
                prediction_detail = f"{latest['score']:.1%} model score"
        cols[0].metric("Prediction", latest["label"], prediction_detail)
        cols[1].metric("Source", latest["source"])
        cols[2].metric("Inference", f"{latest['elapsed_ms']:.0f} ms")
        cols[3].metric("Captured", latest["at"])
    else:
        st.info("No image analyzed in this session yet. Use Analyze image or connect a camera to see predictions here.")

    left, right = st.columns([1.1, 0.9])
    with left:
        st.subheader("Recent alerts")
        show_alert_list(st.session_state.alerts, limit=5)
    with right:
        st.subheader("Latest sensor readings")
        values = st.session_state.latest_sensor_values
        if values:
            st.json(values)
        else:
            st.caption("Connect an MQTT device or try the labeled simulator in Sensors & IoT.")
        st.subheader("Model comparison")
        comparison_path = ROOT / "artifacts" / "classification" / "model_comparison.csv"
        if comparison_path.is_file():
            try:
                import pandas as pd

                comparison = pd.read_csv(comparison_path)
                visible = [column for column in ["model", "best_epoch", "val_accuracy", "val_f1_macro"] if column in comparison]
                st.dataframe(comparison[visible], hide_index=True, use_container_width=True)
            except Exception:
                st.caption("Model comparison report is available in the artifacts folder.")
    st.caption("Metrics shown here come from the held-out project test set. They do not guarantee performance on a new camera or environment.")


elif page == "Analyze image":
    st.subheader("Analyze an image")
    st.write("Upload a JPG or PNG from any device. For continuous camera frames, use Live camera.")
    st.caption("Uploaded images are sent to this app's host for inference. Do not upload private or sensitive images.")
    upload = st.file_uploader("Choose an aerial image", type=["jpg", "jpeg", "png"])
    use_detector = st.checkbox("Also run YOLO object detection", value=True, help="Detection is slower and runs on the dashboard host.")
    if upload is not None:
        try:
            image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
            st.image(image, caption="Input image", use_container_width=True)
            run_image_inference(image, "Image upload", alert_threshold, use_detector, detector_threshold, review_threshold=review_threshold)
        except Exception as error:
            st.error(f"Could not read this image: {error}")


elif page == "Live camera":
    st.subheader("Live camera analysis")
    mode = st.radio("Camera connection", ["Browser camera snapshot", "USB / RTSP / HTTP stream"], horizontal=True)
    if mode == "Browser camera snapshot":
        st.write("Uses a camera available to this browser. Each capture is analyzed when submitted.")
        st.caption("After capture, the image is sent to this app's host for inference. Avoid capturing private content.")
        capture = st.camera_input("Capture an image")
        if capture is not None:
            image = ImageOps.exif_transpose(Image.open(capture)).convert("RGB")
            st.image(image, caption="Browser camera frame", use_container_width=True)
            run_image_inference(image, "Browser camera", alert_threshold, run_detector=False, detector_threshold=detector_threshold, review_threshold=review_threshold)
    else:
        st.write("Enter a host camera index (for example `0`) or an OpenCV-readable RTSP/HTTP stream URL.")
        endpoint = st.text_input(
            "Camera index or stream URL",
            type="password",
            placeholder="0 or rtsp://camera-address/stream",
            help="Credentials in network URLs are hidden. This connection is made from the machine running Streamlit.",
        )
        connect_col, disconnect_col, detector_col = st.columns([1, 1, 2])
        if connect_col.button("Connect camera", type="primary"):
            try:
                if st.session_state.camera_stream is None:
                    st.session_state.camera_stream = CameraStream()
                st.session_state.camera_stream.connect(endpoint)
                st.session_state.camera_active = True
                st.session_state.live_score_history = []
                st.session_state.live_class_history = []
                st.session_state.live_brightness_history = []
                st.success("Camera connected.")
            except Exception as error:
                st.session_state.camera_active = False
                st.error(str(error))
        if disconnect_col.button("Disconnect"):
            if st.session_state.camera_stream is not None:
                st.session_state.camera_stream.disconnect()
            st.session_state.camera_active = False
            st.session_state.live_score_history = []
            st.session_state.live_class_history = []
            st.session_state.live_brightness_history = []
            st.rerun()
        run_live_detector = detector_col.checkbox("Run YOLO on live frames", value=False)
        smoothing_window = st.select_slider(
            "Score smoothing",
            options=[1, 3, 5],
            value=3,
            format_func=lambda count: f"{count} frame" if count == 1 else f"{count} frames",
            help="Averages class scores over recent frames to reduce brief flicker. It can add a few seconds of response delay.",
        )

        @st.fragment(run_every="2s")
        def live_camera_panel() -> None:
            active_stream = st.session_state.camera_stream
            if not st.session_state.camera_active or active_stream is None:
                st.info("Connect a camera to start live frame analysis.")
                return
            frame = active_stream.read()
            if frame is None:
                st.session_state.live_score_history = []
                st.session_state.live_class_history = []
                st.session_state.live_brightness_history = []
                st.warning("No frame arrived. Recent scores were cleared so a camera pause cannot carry over an old drone signal.")
                return
            st.image(frame, caption=f"Live frame · {active_stream.endpoint_label}", use_container_width=True)
            run_image_inference(
                frame,
                active_stream.endpoint_label,
                alert_threshold,
                run_live_detector,
                detector_threshold,
                live_monitor=True,
                smoothing_window=smoothing_window,
                review_threshold=review_threshold,
            )

        live_camera_panel()


elif page == "Sensors & IoT":
    st.subheader("Sensor and device telemetry")
    st.write("Connect any device or gateway that publishes JSON telemetry over MQTT. Device-specific protocols can be bridged into this adapter.")
    secret_mqtt, secret_mqtt_error = mqtt_config_from_secrets()
    if secret_mqtt_error:
        st.error(secret_mqtt_error)
    subscriber: MqttTelemetrySubscriber | None = st.session_state.mqtt_subscriber
    if subscriber:
        if subscriber.connected:
            st.success("MQTT broker connected; waiting for sensor messages.")
        elif subscriber.error:
            st.warning(subscriber.error)
        else:
            st.info("MQTT connection is pending or the broker is offline.")
        if st.button("Disconnect MQTT"):
            subscriber.disconnect()
            st.session_state.mqtt_subscriber = None
            st.rerun()
    elif secret_mqtt:
        st.caption("Broker settings are kept in Streamlit Secrets and are used on the server.")
        if st.button("Connect using saved MQTT settings", type="primary"):
            try:
                st.session_state.mqtt_subscriber = connect_mqtt_from_config(secret_mqtt)
                st.success("Connection requested. Broker status will update when it responds.")
            except Exception as error:
                st.error(f"Could not connect to the configured broker: {error}")
    else:
        st.caption("For a public deployment, configure the broker under Streamlit app Secrets instead of entering credentials here.")
        with st.form("mqtt_connection"):
            broker_col, port_col = st.columns([3, 1])
            host = broker_col.text_input("Broker host", placeholder="broker.example.net")
            port = port_col.number_input("Port", min_value=1, max_value=65535, value=8883)
            topic = st.text_input("Topic filter", value="aerial/+/telemetry", help="MQTT wildcards + and # are supported.")
            auth_col, secret_col = st.columns(2)
            username = auth_col.text_input("Username (optional)")
            password = secret_col.text_input("Password (optional)", type="password")
            use_tls = st.checkbox("Use TLS", value=True)
            connect_mqtt = st.form_submit_button("Connect to MQTT broker", type="primary")
        if connect_mqtt:
            if not host.strip() or not topic.strip():
                st.error("Broker host and topic are required.")
            else:
                new_subscriber = MqttTelemetrySubscriber()
                try:
                    new_subscriber.connect(host, int(port), topic.strip(), username, password, use_tls)
                    st.session_state.mqtt_subscriber = new_subscriber
                    st.success("Connection requested. Broker status will update when it responds.")
                except Exception as error:
                    st.error(f"Could not connect to the broker: {error}")

    @st.fragment(run_every="2s")
    def telemetry_panel() -> None:
        active_subscriber: MqttTelemetrySubscriber | None = st.session_state.mqtt_subscriber
        if active_subscriber is None:
            st.info("No MQTT broker is connected. The simulator below can demonstrate the alert workflow.")
        else:
            if active_subscriber.error:
                st.warning(active_subscriber.error)
            st.caption("Connected" if active_subscriber.connected else "Connecting or offline")
            for message in active_subscriber.drain():
                try:
                    payload = parse_telemetry(message["payload"])
                except ValueError as error:
                    append_alert(
                        {
                            "created_at": message["received_at"],
                            "severity": "warning",
                            "category": "device",
                            "source": message["topic"],
                            "message": f"Invalid MQTT telemetry: {error}",
                        }
                    )
                    continue
                payload.setdefault("device_id", message["topic"].split("/")[-2] if "/" in message["topic"] else message["topic"])
                st.session_state.last_sensor_payload = {
                    "topic": message["topic"],
                    "received_at": message["received_at"],
                    "payload": payload,
                }
                st.session_state.latest_sensor_values = flatten_numeric_values(payload)
                for event in sensor_alerts(payload, sensor_rules, message["topic"], message["received_at"]):
                    append_alert(event)
        show_latest_sensor_reading()

    telemetry_panel()

    st.divider()
    st.subheader("Offline telemetry demo")
    st.caption("This is explicitly simulated; it does not connect to real hardware.")
    if st.button("Inject sample sensor message"):
        payload = {
            "device_id": "demo-gateway-01",
            "temperature_c": 67.2,
            "battery_pct": 78,
            "signal_dbm": -61,
            "status": "online",
        }
        now = utc_now()
        st.session_state.last_sensor_payload = {"topic": "demo/aerial/telemetry", "received_at": now, "payload": payload}
        st.session_state.latest_sensor_values = flatten_numeric_values(payload)
        for event in sensor_alerts(payload, sensor_rules, "demo/aerial/telemetry", now):
            append_alert(event)
        st.success("Simulated message processed. Review the sensor cards and alert feed.")
        show_latest_sensor_reading()


elif page == "Alerts":
    st.subheader("Alert and event history")
    st.caption("Events are stored in a local SQLite database on the dashboard host and survive app restarts. The latest 5,000 can be exported.")
    show_alert_list(st.session_state.alerts, limit=200)
    if st.session_state.alerts:
        import pandas as pd

        export = pd.DataFrame(EVENT_STORE.recent(5000))
        st.download_button(
            "Download recent alert history as CSV",
            data=export.to_csv(index=False).encode("utf-8"),
            file_name="aerial_sentinel_alerts.csv",
            mime="text/csv",
        )


