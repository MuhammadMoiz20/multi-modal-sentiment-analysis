import torch
import torch.nn as nn

class CrossModalAttention(nn.Module):
    """
    Cross-modal attention mechanism to align features.
    """
    def __init__(self, dim=16):
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, text, image, video):
        """
        text, image, video: (batch_size, dim)
        Returns: (batch_size, dim)
        """
        q = self.query(text)
        k = self.key(torch.cat([image, video], dim=0))
        v = self.value(torch.cat([image, video], dim=0))
        attn = self.softmax(torch.matmul(q, k.transpose(-1, -2)))
        out = torch.matmul(attn, v)
        return out


class FusionModule(nn.Module):
    """
    Late aggregation fusion layer.
    """
    def __init__(self, input_dim=16, output_dim=1):
        super().__init__()
        self.fusion = nn.Linear(input_dim * 3, output_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, text, image, video):
        """
        text, image, video: (batch_size, dim)
        Returns: (batch_size, 1)
        """
        x = torch.cat([text, image, video], dim=1)
        x = self.fusion(x)
        return self.sigmoid(x)
