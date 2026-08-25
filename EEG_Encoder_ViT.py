import torch
import torch.nn as nn
import numpy as np
from transformers import ViTModel

def get_1d_sincos_pos_embed(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb
# 把 EEG 时序信号切分成 patch，映射到高维嵌入空间（embedding space），输出 token 序列作为 Transformer 的输入。
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=19, patch_size=100, emb_size=512, signal_length=400):
        super().__init__()
        self.patch_size = patch_size
        self.emb_size = emb_size
        self.signal_length = signal_length

        # 共用一个卷积层
        self.proj = nn.Conv1d(1, emb_size, kernel_size=patch_size, stride=patch_size)

        # self.layer_norm = nn.LayerNorm(emb_size)
        # self.gelu = nn.GELU()

        # 使用时间+空间位置编码
        # 因为 Transformer 不具备时序信息，所以需要显式加入位置编码。
        # 这里做了一个 全局 learnable position embedding，包括：所有通道，所有 patch 位置
        # print(signal_length, patch_size)
        # signal_length // patch_size
        self.pos_embed = nn.Parameter(torch.randn(in_channels * (signal_length // patch_size), emb_size)) # , requires_grad=False
        # print(self.pos_embed.shape)
        # # 每个通道单独的空间位置编码
        # self.channel_pos_embed = nn.Parameter(torch.randn(in_channels, emb_size))

        # # 初始化位置编码
        # self.initialize_pos_embed()

    def initialize_pos_embed(self):
        pos_embed = get_1d_sincos_pos_embed(self.pos_embed.shape[-1], np.arange(self.pos_embed.shape[0]))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float())
    
    def forward(self, x):
        B, C, L = x.shape  # B: batch size, C: channels, L: signal length
        tokens = []
        # 每个通道获得 4 个 patch token
        for i in range(C):
            channel_tokens = self.proj(x[:, i:i+1, :]).flatten(2).transpose(1, 2)  # (B, num_patches, emb_size)
            # channel_tokens = self.proj[i](x[:, i:i+1, :]).flatten(2).transpose(1, 2)  # (B, num_patches, emb_size)
            # channel_tokens = self.layer_norm(channel_tokens)  # 对每个通道进行归一化
            # channel_tokens = self.gelu(channel_tokens)  # GELU 激活
            # channel_tokens = channel_tokens + self.channel_pos_embed[i]
            tokens.append(channel_tokens)
        x = torch.cat(tokens, dim=1)  # (B, num_patches * C, emb_size)
        # 加上位置编码
        x = x + self.pos_embed  # (B, num_patches * C, emb_size)
        return x

class Attention(nn.Module):
    def __init__(self, emb_size, num_heads):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.qkv = nn.Linear(emb_size, emb_size * 3)
        self.proj = nn.Linear(emb_size, emb_size)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * (C // self.num_heads) ** -0.5
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x

class TransformerEncoderLayer(nn.Module):
    def __init__(self, emb_size, num_heads, mlp_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(emb_size)
        self.attn = Attention(emb_size, num_heads)
        self.norm2 = nn.LayerNorm(emb_size)
        self.mlp = nn.Sequential(
            nn.Linear(emb_size, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, emb_size),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class EEG_ViT(nn.Module):
    def __init__(self, in_channels=19, patch_size=100, emb_size=512, signal_length=200, depth=6, num_heads=8, mlp_dim=1024):
        super().__init__()
        # patch_size: 将时间序列按长度为 100 的 patch 进行分割。类似图像中分成若干个 16x16 patch。
        self.patch_embed = PatchEmbedding(in_channels, patch_size, emb_size, signal_length)
        self.transformer = nn.Sequential(*[
            TransformerEncoderLayer(emb_size, num_heads, mlp_dim)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(emb_size)

    def forward(self, x):
        x = self.patch_embed(x)
        if isinstance(self.transformer, nn.Sequential):
            x = self.transformer(x)
        else:
            # 如果 self.transformer 是预训练模型的 encoder，我们需要提取 last_hidden_state
            x = self.transformer(x).last_hidden_state
        x = self.norm(x)
        x = x.mean(dim=1)  # 对所有 token 进行平均池化
        return x
    
def load_pretrained_transformer(model, pretrained_model_path):
    # 加载本地预训练的 ViT 模型
    pretrained_vit = ViTModel.from_pretrained(pretrained_model_path)
    
    # 替换现有模型的 transformer 块
    model.transformer = pretrained_vit.encoder
    
    return model

def EEG_ViT_small(**kwargs):
    return EEG_ViT(emb_size=256, depth=6, num_heads=4, mlp_dim=512, **kwargs)

def EEG_ViT_medium(**kwargs):
    return EEG_ViT(emb_size=512, depth=6, num_heads=8, mlp_dim=1024, **kwargs)

def EEG_ViT_large(**kwargs):
    return EEG_ViT(emb_size=512, depth=8, num_heads=8, mlp_dim=2048, **kwargs)

def EEG_ViT_huge(**kwargs):
    return EEG_ViT(emb_size=768, depth=12, num_heads=12, mlp_dim=3072, **kwargs)

EEG_ViT_models = {
    'EEG_ViT_small': EEG_ViT_small, 'EEG_ViT_medium': EEG_ViT_medium, 'EEG_ViT_large': EEG_ViT_large, 'EEG_ViT_huge': EEG_ViT_huge
}

if __name__ == '__main__':
    local_model_path = './pretrains/ViT'

    # 加载本地预训练的 ViT 模型
    x = torch.randn(8, 58, 1024)
    model = EEG_ViT_models['EEG_ViT_medium'](in_channels=58, patch_size=256, signal_length=1024)
    # model = load_pretrained_transformer(model, local_model_path)
    
    # 计算并打印模型的总参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型的总参数量: {total_params}")

    # 打印transformer部分的参数量
    transformer_params = sum(p.numel() for p in model.transformer.parameters())
    print(f"transformer部分的参数量: {transformer_params}")

    print(model(x).shape)  # torch.Size([8, 512])