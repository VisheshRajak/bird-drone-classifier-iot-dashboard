from __future__ import annotations

import csv
import html
from pathlib import Path


FIELDS = [
    "model",
    "checkpoint",
    "best_epoch",
    "train_accuracy",
    "val_accuracy",
    "val_precision_macro",
    "val_recall_macro",
    "val_f1_macro",
    "accuracy_generalization_gap",
    "training_seconds",
]


def _write_validation_chart(path: Path, rows: list[dict]) -> None:
    """Write a dependency-free SVG chart using validation metrics only."""
    labels = {
        "custom_cnn": "Custom CNN",
        "resnet50": "ResNet50",
        "mobilenet_v3_large": "MobileNetV3",
        "efficientnet_b0": "EfficientNet B0",
    }
    ordered = sorted(rows, key=lambda row: float(row.get("val_f1_macro") or 0), reverse=True)
    width, height = 820, 430
    left, top, plot_width, plot_height = 76, 94, 700, 250
    group_width = plot_width / max(len(ordered), 1)
    bar_width = min(34, group_width * 0.26)
    colors = {"Validation accuracy": "#2563eb", "Macro F1": "#0f766e"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2:.0f}" y="36" text-anchor="middle" font-family="Arial,sans-serif" font-size="22" font-weight="700" fill="#172033">Validation model comparison</text>',
        '<text x="410" y="62" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" fill="#475569">Models ranked by validation macro F1 · test split not used</text>',
    ]
    for tick in range(5):
        value = tick / 4
        y = top + plot_height * (1 - value)
        parts.append(f'<path d="M {left} {y:.1f} H {left + plot_width}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="11" fill="#64748b">{value:.2f}</text>')
    parts.append(f'<path d="M {left} {top} V {top + plot_height} H {left + plot_width}" fill="none" stroke="#64748b" stroke-width="1.5"/>')
    for index, row in enumerate(ordered):
        center = left + group_width * (index + 0.5)
        values = [
            ("Validation accuracy", float(row.get("val_accuracy") or 0)),
            ("Macro F1", float(row.get("val_f1_macro") or 0)),
        ]
        for offset, (label, value) in enumerate(values):
            x = center + (offset - 0.5) * (bar_width + 4)
            bar_height = max(0.0, min(1.0, value)) * plot_height
            y = top + plot_height - bar_height
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" rx="4" fill="{colors[label]}"/>')
            parts.append(f'<text x="{x + bar_width/2:.1f}" y="{y - 7:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10" fill="#334155">{value:.2f}</text>')
        model_label = labels.get(str(row.get("model")), str(row.get("model")))
        parts.append(f'<text x="{center:.1f}" y="{top + plot_height + 24}" text-anchor="middle" font-family="Arial,sans-serif" font-size="11" fill="#334155">{html.escape(model_label)}</text>')
    legend_y = height - 30
    for index, label in enumerate(colors):
        x = width / 2 - 120 + index * 145
        parts.append(f'<rect x="{x:.1f}" y="{legend_y - 12}" width="14" height="14" rx="3" fill="{colors[label]}"/>')
        parts.append(f'<text x="{x + 21:.1f}" y="{legend_y}" font-family="Arial,sans-serif" font-size="12" fill="#334155">{html.escape(label)}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_comparison(output_dir: str | Path, rows: list[dict]) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "model_comparison.csv"
    existing = {}
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as stream:
            existing = {row["model"]: row for row in csv.DictReader(stream)}
    for row in rows:
        existing[row["model"]] = {key: row.get(key, "") for key in FIELDS}

    ordered = sorted(existing.values(), key=lambda row: float(row.get("val_f1_macro") or 0), reverse=True)
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(ordered)

    lines = [
        "# Classifier model comparison",
        "",
        "Models are ranked by validation macro F1. The held-out test set is not used for model selection.",
        "",
        "| Model | Best epoch | Train accuracy | Validation accuracy | Accuracy gap | Macro precision | Macro recall | Macro F1 | Training time (min) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ordered:
        elapsed = float(row.get("training_seconds") or 0) / 60
        lines.append(
            f"| {row['model']} | {row['best_epoch']} | {float(row['train_accuracy']):.4f} | "
            f"{float(row['val_accuracy']):.4f} | {float(row['accuracy_generalization_gap']):.4f} | "
            f"{float(row['val_precision_macro']):.4f} | {float(row['val_recall_macro']):.4f} | "
            f"{float(row['val_f1_macro']):.4f} | {elapsed:.1f} |"
        )
    lines.extend(
        [
            "",
            "The top row is the current validation leader. Evaluate that checkpoint on the test split once before reporting final performance.",
            "The accuracy gap is train accuracy minus validation accuracy at the selected epoch; a larger positive gap can signal overfitting.",
            "",
            "Checkpoint paths are recorded in `model_comparison.csv`.",
        ]
    )
    (root / "model_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_validation_chart(root / "model_comparison.svg", ordered)
