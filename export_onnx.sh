#!/usr/bin/env bash
# scripts/export_onnx.sh
# Usage: ./export_onnx.sh checkpoints/best.pth models/emotion.onnx
set -e
CKPT=${1:-checkpoints/best.pth}
OUT=${2:-models/emotion.onnx}
python - <<PY
import torch
from src.models.model import EmotionNet
import sys
device='cpu'
model = EmotionNet(num_classes=7, pretrained=False)
ckpt = torch.load("$CKPT", map_location=device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
dummy = torch.randn(1,3,112,112)
torch.onnx.export(model, dummy, "$OUT", opset_version=13, input_names=['input'], output_names=['logits'], dynamic_axes={'input':{0:'batch_size'}, 'logits':{0:'batch_size'}})
print("Exported ONNX to $OUT")
PY
