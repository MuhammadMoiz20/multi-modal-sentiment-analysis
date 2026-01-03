import torch
import torch.nn as nn


class ImageEncoder(nn.Module):
    """
    ResNet-50 style image encoder for sentiment analysis.
    """
    def __init__(self, input_channels=3, output_dim=16):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.fc = nn.Linear(64 * 16 * 16, output_dim)  # Assume 32x32 input
        self.dropout = nn.Dropout(0.1)
        self.activation = nn.ReLU()

    def forward(self, x):
        """
        x: (batch_size, 3, 32, 32)
        Returns: (batch_size, output_dim)
        """
        x = self.conv1(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.dropout(x)
        return self.activation(x)