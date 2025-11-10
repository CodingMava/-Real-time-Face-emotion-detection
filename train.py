# src/train.py
"""
Simple training script for EmotionNet on FER-like datasets.
This is intentionally minimal but production-structured:
- uses PyTorch DataLoader
- supports mixed precision
- saves best checkpoint
"""

import os
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from PIL import Image
import numpy as np
from models.model import EmotionNet
from sklearn.metrics import f1_score
from tqdm import tqdm

# Minimal FER2013 CSV loader (expects image pixels in CSV, or you can implement custom loader)
class FER2013Dataset(Dataset):
    def __init__(self, csv_path, split='train', transform=None):
        # Expects CSV with columns: emotion,pixels,Usage
        import pandas as pd
        df = pd.read_csv(csv_path)
        if split != 'all':
            df = df[df['Usage'] == ('Training' if split=='train' else 'PublicTest')]
        self.pixels = df['pixels'].values
        self.labels = df['emotion'].values.astype(np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        px = np.fromstring(self.pixels[idx], sep=' ', dtype=np.uint8)
        img = Image.fromarray(px.reshape(48,48)).convert('RGB')
        if self.transform:
            img = self.transform(img)
        label = int(self.labels[idx])
        return img, label

def train_epoch(model, loader, opt, device, scaler, loss_fn):
    model.train()
    total_loss = 0.0
    preds, truths = [], []
    for x, y in tqdm(loader, desc='train'):
        x = x.to(device)
        y = y.to(device)
        opt.zero_grad()
        with torch.cuda.amp.autocast(enabled=(scaler is not None)):
            logits = model(x)
            loss = loss_fn(logits, y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        total_loss += loss.item() * x.size(0)
        preds.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
        truths.extend(y.cpu().numpy().tolist())
    avg_loss = total_loss / len(loader.dataset)
    f1 = f1_score(truths, preds, average='macro')
    return avg_loss, f1

def eval_epoch(model, loader, device, loss_fn):
    model.eval()
    total_loss = 0.0
    preds, truths = [], []
    with torch.no_grad():
        for x, y in tqdm(loader, desc='eval'):
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            total_loss += loss.item() * x.size(0)
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
            truths.extend(y.cpu().numpy().tolist())
    avg_loss = total_loss / len(loader.dataset)
    f1 = f1_score(truths, preds, average='macro')
    return avg_loss, f1

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    transform = T.Compose([
        T.Resize((112,112)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    train_ds = FER2013Dataset(args.csv, split='train', transform=transform)
    val_ds = FER2013Dataset(args.csv, split='val', transform=transform) if args.val_csv is None else FER2013Dataset(args.val_csv, split='train', transform=transform)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = EmotionNet(num_classes=args.num_classes, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    scaler = torch.cuda.amp.GradScaler() if (device.type == 'cuda' and args.amp) else None

    best_f1 = 0.0
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    for epoch in range(1, args.epochs+1):
        train_loss, train_f1 = train_epoch(model, train_loader, optimizer, device, scaler, loss_fn)
        val_loss, val_f1 = eval_epoch(model, val_loader, device, loss_fn)
        scheduler.step()
        print(f"Epoch {epoch}/{args.epochs} | train_loss {train_loss:.4f} f1 {train_f1:.4f} | val_loss {val_loss:.4f} f1 {val_f1:.4f}")
        # save
        ckpt = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_f1': val_f1
        }
        torch.save(ckpt, os.path.join(args.checkpoint_dir, f'checkpoint_epoch{epoch}.pth'))
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(ckpt, os.path.join(args.checkpoint_dir, 'best.pth'))
    print("Training finished. Best val f1:", best_f1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, default='data/fer2013.csv', help='FER2013 csv path')
    parser.add_argument('--val_csv', type=str, default=None, help='optional separate val csv')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--num_classes', type=int, default=7)
    parser.add_argument('--amp', action='store_true', help='use mixed precision')
    parser.add_argument('--cpu', action='store_true', help='force cpu')
    args = parser.parse_args()
    main(args)
