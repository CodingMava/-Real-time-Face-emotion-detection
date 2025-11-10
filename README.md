# Real-Time Face Emotion Detection (Edge-Ready)

This repository contains a production-oriented, end-to-end project to build a *real-time face emotion detection* service.  
It includes training, inference, a FastAPI server, ONNX export script, and Dockerfile for containerized deployment.

## Features
- Mobile-first classifier (MobileNetV3 backbone)
- Face cropping via MTCNN (facenet-pytorch)
- Training script with AMP support
- FastAPI inference endpoint (`/predict`)
- ONNX export script for edge deployment

## Quickstart (Local, CPU)

1. Create venv and install dependencies:
```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
