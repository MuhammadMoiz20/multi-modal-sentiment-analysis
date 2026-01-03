import torch
import torch.nn as nn

class TextEncoder(nn.Module):
    """
    BERT-based text encoder for sentiment analysis.
    """
    def __init__(self, hidden_size=768, output_dim=16):
        super().__init__()
        self.bert = nn.Linear(hidden_size, output_dim)
        self.dropout = nn.Dropout(0.1)
        self.activation = nn.ReLU()

    def forward(self, x):
        """
        x: (batch_size, seq_len, hidden_size)
        Returns: (batch_size, output_dim)
        """
        x = self.bert(x.mean(dim=1))  # Pool over sequence
        x = self.dropout(x)
        return self.activation(x)
