from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import math
import json
from numbers import Real
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def flatten_numeric_values(payload: Mapping[str, Any]) -> dict[str, float]:
    """Return numeric telemetry values under both dotted and leaf names."""
    values: dict[str, float] = {}

    def visit(value: Any, prefix: str = "") -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                name = f"{prefix}.{key}" if prefix else str(key)
                visit(child, name)
        elif isinstance(value, Real) and not isinstance(value, bool):
            numeric = float(value)
            if not math.isfinite(numeric):
                return
            values[prefix] = numeric
            if prefix:
                values.setdefault(prefix.rsplit(".", 1)[-1], numeric)
        elif isinstance(value, str):
            try:
                numeric = float(value.strip())
            except ValueError:
                return
            if not value.strip() or not math.isfinite(numeric):
                return
            values[prefix] = numeric
            if prefix:
                values.setdefault(prefix.rsplit(".", 1)[-1], numeric)

    visit(payload)
    return values


def parse_sensor_rules(raw: str) -> dict[str, dict[str, Any]]:
    """Validate dashboard rule JSON and normalize its severity settings."""
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Rules must be a JSON object keyed by sensor name.")
    rules: dict[str, dict[str, Any]] = {}
    for key, item in parsed.items():
        if not isinstance(key, str) or not key.strip() or not isinstance(item, dict):
            raise ValueError("Each sensor rule must map a non-empty sensor name to an object.")
        rule: dict[str, Any] = {}
        for bound in ("min", "max"):
            if bound in item:
                value = item[bound]
                if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
                    raise ValueError(f"{key}.{bound} must be a finite number.")
                rule[bound] = float(value)
        if not rule:
            raise ValueError(f"{key} must include a min or max bound.")
        if "min" in rule and "max" in rule and rule["min"] > rule["max"]:
            raise ValueError(f"{key} has min greater than max.")
        severity = str(item.get("severity", "warning")).lower()
        rule["severity"] = severity if severity in {"critical", "warning", "info"} else "warning"
        rules[key] = rule
    return rules


def sensor_alerts(
    payload: Mapping[str, Any],
    rules: Mapping[str, Mapping[str, Any]],
    source: str,
    received_at: str | None = None,
) -> list[dict[str, Any]]:
    """Evaluate configured numeric bounds and device-reported alarm flags."""
    created_at = received_at or utc_now()
    values = flatten_numeric_values(payload)
    events: list[dict[str, Any]] = []
    device = str(payload.get("device_id") or payload.get("device") or source)

    for field, rule in rules.items():
        if field not in values:
            continue
        value = values[field]
        minimum = rule.get("min")
        maximum = rule.get("max")
        exceeded = (minimum is not None and value < float(minimum)) or (
            maximum is not None and value > float(maximum)
        )
        if not exceeded:
            continue
        bounds = []
        if minimum is not None:
            bounds.append(f"min {minimum}")
        if maximum is not None:
            bounds.append(f"max {maximum}")
        events.append(
            {
                "created_at": created_at,
                "severity": str(rule.get("severity", "warning")).lower(),
                "category": "sensor",
                "source": device,
                "message": f"{field}={value:g} exceeded configured bounds ({', '.join(bounds)}).",
                "field": field,
                "value": value,
            }
        )

    reported = payload.get("alert")
    if reported:
        if isinstance(reported, Mapping):
            message = str(reported.get("message") or reported.get("type") or "Device reported an alert")
            severity = str(reported.get("severity", "warning")).lower()
        else:
            message = str(reported) if not isinstance(reported, bool) else "Device reported an alert"
            severity = str(payload.get("severity", "warning")).lower()
        events.append(
            {
                "created_at": created_at,
                "severity": severity if severity in {"critical", "warning", "info"} else "warning",
                "category": "device",
                "source": device,
                "message": message[:300],
            }
        )
    return events


def vision_alert(
    label: str,
    score: float,
    threshold: float,
    source: str,
    created_at: str | None = None,
) -> dict[str, Any] | None:
    """Create a review alert only for a high-scoring drone prediction."""
    if label.casefold() != "drone" or score < threshold:
        return None
    return {
        "created_at": created_at or utc_now(),
        "severity": "warning",
        "category": "vision",
        "source": source,
        "message": f"Drone-like object detected ({score:.1%} model score); human review recommended.",
        "label": label,
        "score": float(score),
    }
