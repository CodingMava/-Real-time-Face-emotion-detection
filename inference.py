# src/inference.py
import argparse
import cv2
import torch
from models.model import load_model
from utils import get_transform, crop_faces, LABELS
import numpy as np
from PIL import Image

def predict_image(model, img_path, device='cpu'):
    orig = cv2.imread(img_path)
    if orig is None:
        raise FileNotFoundError(img_path)
    crops, boxes = crop_faces(orig, device=device)
    transform = get_transform()
    results = []
    if len(crops) == 0:
        return {'faces': []}
    for c, b in zip(crops, boxes):
        x = transform(c).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            label = LABELS[int(probs.argmax())]
        results.append({
            'box': [int(v) for v in b],
            'label': label,
            'probs': probs.tolist()
        })
    return {'faces': results}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--img', type=str, required=True)
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_model(args.checkpoint, device=device)
    out = predict_image(model, args.img, device=device)
    import json
    print(json.dumps(out, indent=2))
