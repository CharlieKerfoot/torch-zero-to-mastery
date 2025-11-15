import torch
from torch import nn


class torch_vit(nn.Module):
    def __init__(self, embed_dim=768, channels=3, img_size=224, patch_size=16, num_layers=12, mlp_size=3072, heads=12, encoder_dropout=0.1, embed_dropout=0.1, num_classes=1000):
        super().__init__()
        self.num_patches = (img_size**2)//(patch_size**2)

        # Patch Embedding
        self.patcher = nn.Conv2d(in_channels=channels, out_channels=embed_dim,
                                 kernel_size=patch_size, stride=patch_size, padding=0)
        self.flatten = nn.Flatten(start_dim=2, end_dim=3)

        self.class_embedding = nn.Parameter(
            torch.randn(1, 1, embed_dim), requires_grad=True)
        self.position_embedding = nn.Parameter(torch.randn(
            1, self.num_patches+1, embed_dim), requires_grad=True)

        self.embedding_dropout = nn.Dropout(p=embed_dropout)
        self.transformer_encoder_layer = nn.TransformerEncoderLayer(
            embed_dim, heads, mlp_size, encoder_dropout, 'gelu', batch_first=True, norm_first=True)
        self.transformer_encoder = nn.TransformerEncoder(
            self.transformer_encoder_layer, num_layers)

        self.classifier = nn.Sequential(
            nn.LayerNorm(normalized_shape=embed_dim),
            nn.Linear(in_features=embed_dim, out_features=num_classes)
        )

    def forward(self, x):
        batch_size = x.shape[0]

        class_token = self.class_embedding.expand(batch_size, -1, -1)
        x = self.flatten(self.patcher(x)).permute(0, 2, 1)

        x = torch.cat((x, class_token), dim=1)
        x += self.position_embedding

        x = self.embedding_dropout(x)

        x = self.transformer_encoder(x)

        x = self.classifier(x[:, 0])
