import torch
import torch.nn as nn


class VideoEncoder(nn.Module):
    """
    CNN-RNN for video sentiment analysis.
    """
    def __init__(self, input_channels=3, frame_size=32, output_dim=16, num_frames=10):
        super().__init__()
        self.conv = nn.Conv3d(input_channels, 32, kernel_size=(3, 3, 3), padding=1)
        self.pool = nn.MaxPool3d(kernel_size=(2, 2, 2))
        self.rnn = nn.LSTM(32 * 8 * 8, output_dim, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(0.1)
        self.activation = nn.ReLU()

    def forward(self, x):
        """
        x: (batch_size, num_frames, 3, 32, 32)
        Returns: (batch_size, output_dim)
        """
        x = self.conv(x)
        x = self.pool(x)
        x = x.view(x.size(0), x.size(2), -1)  # (B, T, F)
        x, _ = self.rnn(x)
        x = self.dropout(x[:, -1])  # Last frame
        return self.activation(x)