from __future__ import annotations

import json
import queue
import threading
import uuid
from datetime import datetime, timezone
from typing import Any


def parse_telemetry(payload: str | bytes) -> dict[str, Any]:
    """Parse a JSON object; accept a plain numeric payload as ``value``."""
    text = payload.decode("utf-8", errors="replace") if isinstance(payload, bytes) else payload
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        try:
            return {"value": float(text.strip())}
        except ValueError as error:
            raise ValueError("MQTT payload must be a JSON object or a plain number.") from error
    if isinstance(decoded, dict):
        return decoded
    if isinstance(decoded, (int, float)) and not isinstance(decoded, bool):
        return {"value": float(decoded)}
    raise ValueError("MQTT JSON payload must be an object or a number.")


class MqttTelemetrySubscriber:
    """Thread-safe MQTT subscriber that hands decoded text to the UI thread."""

    def __init__(self, max_queue_size: int = 1000) -> None:
        self.messages: queue.Queue[dict[str, str]] = queue.Queue(maxsize=max_queue_size)
        self._connected = threading.Event()
        self._client: Any | None = None
        self._error: str | None = None

    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    @property
    def error(self) -> str | None:
        return self._error

    def connect(
        self,
        host: str,
        port: int,
        topic: str,
        username: str = "",
        password: str = "",
        use_tls: bool = False,
    ) -> None:
        self.disconnect()
        try:
            import paho.mqtt.client as mqtt
        except ImportError as error:
            raise RuntimeError("MQTT support is missing. Install the project requirements first.") from error

        client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"bird-drone-dashboard-{uuid.uuid4().hex[:10]}",
        )
        if username:
            client.username_pw_set(username, password or None)
        if use_tls:
            client.tls_set()

        def on_connect(client_obj, userdata, flags, reason_code, properties) -> None:
            del userdata, flags, properties
            if getattr(reason_code, "is_failure", False):
                self._error = f"MQTT broker rejected the connection: {reason_code}"
                self._connected.clear()
                return
            self._error = None
            self._connected.set()
            client_obj.subscribe(topic)

        def on_disconnect(client_obj, userdata, disconnect_flags, reason_code, properties) -> None:
            del client_obj, userdata, disconnect_flags, properties
            self._connected.clear()
            if getattr(reason_code, "is_failure", False):
                self._error = f"MQTT connection closed: {reason_code}"

        def on_message(client_obj, userdata, message) -> None:
            del client_obj, userdata
            item = {
                "topic": str(message.topic),
                "received_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "payload": message.payload.decode("utf-8", errors="replace"),
            }
            try:
                self.messages.put_nowait(item)
            except queue.Full:
                try:
                    self.messages.get_nowait()
                except queue.Empty:
                    pass
                self.messages.put_nowait(item)

        client.on_connect = on_connect
        client.on_disconnect = on_disconnect
        client.on_message = on_message
        try:
            client.connect(host.strip(), int(port), keepalive=30)
            client.loop_start()
        except Exception:
            try:
                client.loop_stop()
            finally:
                raise
        self._client = client

    def drain(self, limit: int = 200) -> list[dict[str, str]]:
        items = []
        for _ in range(limit):
            try:
                items.append(self.messages.get_nowait())
            except queue.Empty:
                break
        return items

    def disconnect(self) -> None:
        client, self._client = self._client, None
        self._connected.clear()
        if client is not None:
            try:
                client.disconnect()
            finally:
                client.loop_stop()
