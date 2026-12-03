from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image, ImageOps

from bird_drone.data import image_transforms
from bird_drone.models import create_model


def load_classifier(checkpoint_path: str | Path):
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Classifier checkpoint not found: {path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    model_name = checkpoint["model_name"]
    class_names = checkpoint["class_names"]
    model = create_model(model_name, len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    transform = image_transforms(False, int(checkpoint.get("image_size", 224)))
    return model, checkpoint, transform, device


def predict_image(model, checkpoint: dict, transform, device, image: Image.Image) -> dict[str, float]:
    image = ImageOps.exif_transpose(image).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        scores = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()
    return {str(name).title(): float(score) for name, score in zip(checkpoint["class_names"], scores)}
