import torch
import torch.nn as nn
from torchvision import models

class DeepfakeModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = models.mobilenet_v2(pretrained=True)
        self.cnn.classifier = nn.Identity()

        self.lstm = nn.LSTM(input_size=1280, hidden_size=256, batch_first=True)

        self.fc = nn.Sequential(
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        batch, seq, c, h, w = x.shape
        x = x.view(batch*seq, c, h, w)

        features = self.cnn(x)
        features = features.view(batch, seq, -1)

        lstm_out, _ = self.lstm(features)
        out = lstm_out[:, -1, :]

        return self.fc(out)