import torch
import torch.nn as nn
from .text_encoder import TextEncoder
from .image_encoder import ImageEncoder
from .video_encoder import VideoEncoder
from .fusion_module import CrossModalAttention, FusionModule

class MultiModalSentimentModel(nn.Module):
    """
    End-to-end multi-modal sentiment analysis model.
    """
    def __init__(self, hidden_size=768, output_dim=16):
        super().__init__()
        self.text_encoder = TextEncoder(hidden_size, output_dim)
        self.image_encoder = ImageEncoder(3, output_dim)
        self.video_encoder = VideoEncoder(3, 32, output_dim, 10)
        self.attention = CrossModalAttention(output_dim)
        self.fusion = FusionModule(output_dim, 1)

    def forward(self, text, image, video):
        """
        text: (batch_size, seq_len, hidden_size)
        image: (batch_size, 3, 32, 32)
        video: (batch_size, 10, 3, 32, 32)
        Returns: (batch_size, 1)
        """
        text_feat = self.text_encoder(text)
        image_feat = self.image_encoder(image)
        video_feat = self.video_encoder(video)

        # Cross-modal attention
        fused = self.attention(text_feat, image_feat, video_feat)

        # Late fusion
        output = self.fusion(text_feat, image_feat, video_feat)
        return output
