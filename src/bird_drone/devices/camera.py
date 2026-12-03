from __future__ import annotations

from typing import Any

from PIL import Image


class CameraStream:
    """OpenCV-backed USB, RTSP, or HTTP camera reader.

    A numeric endpoint such as ``0`` selects a camera attached to the host
    running Streamlit. Network cameras should expose an OpenCV-readable URL.
    Browser-attached cameras use Streamlit's camera input widget instead.
    """

    def __init__(self) -> None:
        self._capture: Any | None = None
        self._endpoint: str | None = None

    @property
    def connected(self) -> bool:
        return self._capture is not None and bool(self._capture.isOpened())

    @staticmethod
    def _source(endpoint: str) -> int | str:
        value = endpoint.strip()
        if not value:
            raise ValueError("Enter a camera index or an RTSP/HTTP stream URL.")
        if value.isdecimal():
            return int(value)
        if not value.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
            raise ValueError("Camera URLs must use RTSP, RTSPS, HTTP, or HTTPS.")
        return value

    def connect(self, endpoint: str) -> None:
        self.disconnect()
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError(
                "OpenCV is not installed. Install the project requirements to use USB or network cameras."
            ) from error

        source = self._source(endpoint)
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError("Could not open that camera. Check the index, URL, credentials, and network access.")
        try:
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self._capture = capture
        self._endpoint = endpoint.strip()

    def read(self) -> Image.Image | None:
        if not self.connected:
            return None
        import cv2

        ok, frame = self._capture.read()
        if not ok or frame is None:
            return None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    @property
    def endpoint_label(self) -> str:
        if self._endpoint and self._endpoint.isdecimal():
            return f"USB camera {self._endpoint}"
        return "Network camera"

    def disconnect(self) -> None:
        if self._capture is not None:
            try:
                self._capture.release()
            finally:
                self._capture = None
                self._endpoint = None
