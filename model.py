"""Transformer-based multi-horizon beam predictor (Fig. 2 of the paper).

Per image: ResNet34 feature map -> learnable spatial positional embedding ->
spatial tokens aggregated by multi-head attention with one learnable query.
Per sequence: learnable temporal positional embedding -> concatenation with
J+1 learnable horizon queries -> M-layer transformer encoder -> one
prediction head per horizon (current slot t and future slots t+1..t+J).
"""

import torch
import torch.nn as nn
import torchvision.models as tvm


class BeamPredictor(nn.Module):
    def __init__(
        self,
        num_beams=64,
        num_horizons=4,
        seq_len=8,
        d_model=256,
        num_heads=8,
        num_layers=4,
        dropout=0.1,
        pretrained=True,
    ):
        super().__init__()
        weights = tvm.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = tvm.resnet34(weights=weights)
        # Keep the convolutional trunk only (no global pooling / classifier).
        self.encoder = nn.Sequential(*list(resnet.children())[:-2])  # [B*T, 512, 7, 7]
        self.proj = nn.Conv2d(512, d_model, kernel_size=1)

        # Spatial embedding.
        self.spatial_pos = nn.Parameter(torch.zeros(1, d_model, 7, 7))
        self.spatial_query = nn.Parameter(torch.zeros(1, 1, d_model))
        self.spatial_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.spatial_norm = nn.LayerNorm(d_model)

        # Temporal modeling.
        self.temporal_pos = nn.Parameter(torch.zeros(seq_len, d_model))
        self.horizon_queries = nn.Parameter(torch.zeros(num_horizons, d_model))
        self.input_norm = nn.LayerNorm(d_model)
        self.input_drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model, num_heads, dim_feedforward=4 * d_model, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.output_norm = nn.LayerNorm(d_model)

        # Multi-horizon prediction heads.
        self.heads = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_beams)) for _ in range(num_horizons)]
        )

        for p in (self.spatial_pos, self.spatial_query, self.temporal_pos, self.horizon_queries):
            nn.init.trunc_normal_(p, std=0.02)

    def forward(self, x):
        """x: [B, T, 3, 224, 224] -> logits [B, J+1, num_beams]."""
        b, t = x.shape[:2]
        f = self.proj(self.encoder(x.flatten(0, 1)))           # [B*T, D, 7, 7]
        f = f + self.spatial_pos
        tokens = f.flatten(2).transpose(1, 2)                   # [B*T, 49, D]
        q = self.spatial_query.expand(tokens.shape[0], -1, -1)
        slot, _ = self.spatial_attn(q, tokens, tokens)          # [B*T, 1, D]
        slot = self.spatial_norm(slot).reshape(b, t, -1)        # [B, T, D]

        seq = slot + self.temporal_pos[:t]
        seq = torch.cat([seq, self.horizon_queries.expand(b, -1, -1)], dim=1)
        out = self.transformer(self.input_drop(self.input_norm(seq)))
        out = self.output_norm(out[:, t:])                      # horizon-query outputs
        return torch.stack([head(out[:, j]) for j, head in enumerate(self.heads)], dim=1)
