# src/utils.py
import os
import cv2
import torch
import numpy as np
from torchvision import transforms
from facenet_pytorch import MTCNN
from PIL import Image

# Face detector (MTCNN) for cropping faces
_mtcnn = None

def get_mtcnn(device='cpu', min_face_size=40):
    global _mtcnn
    if _mtcnn is None:
        _mtcnn = MTCNN(keep_all=True, device=device, min_face_size=min_face_size)
    return _mtcnn

def crop_faces(frame_bgr, device='cpu'):
    """
    Detect faces and return list of PIL images cropped and resized.
    Input: frame (BGR numpy)
    """
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img_rgb)
    mtcnn = get_mtcnn(device=device)
    boxes, _ = mtcnn.detect(pil)
    crops = []
    if boxes is None:
        return crops, []
    for box in boxes:
        x1, y1, x2, y2 = [int(max(0, v)) for v in box]
        crop = pil.crop((x1, y1, x2, y2)).resize((112,112))
        crops.append(crop)
    return crops, boxes

# transforms for model input
def get_transform():
    return transforms.Compose([
        transforms.Resize((112,112)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

LABELS = ['neutral','happy','sad','angry','surprise','disgust','fear']
