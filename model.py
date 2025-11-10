# src/models/model.py
import torch
import torch.nn as nn
import torchvision.models as models

class EmotionNet(nn.Module):
    """
    Mobile-first emotion classifier. Use a MobileNetV3 small backbone from torchvision.
    Output: num_classes logits.
    """
    def __init__(self, num_classes=7, pretrained=True):
        super().__init__()
        # load mobilenet_v3_small backbone
        backbone = models.mobilenet_v3_small(pretrained=pretrained)
        # remove classifier, get features dimension
        if hasattr(backbone, 'classifier'):
            in_features = backbone.classifier[0].in_features
            # replace classifier with identity to use feature extractor
            backbone.classifier = nn.Identity()
        else:
            # fallback: use last conv out channels
            in_features = 576

        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        feats = self.backbone(x)  # shape [B, in_features]
        logits = self.head(feats)
        return logits

def load_model(checkpoint_path=None, device='cpu', num_classes=7):
    model = EmotionNet(num_classes=num_classes)
    model.to(device)
    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model
