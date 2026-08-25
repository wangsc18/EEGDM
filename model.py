import numpy as np
import torch
import torch.nn as nn
import os
import math
import Augmentation as aug
from sklearn.decomposition import IncrementalPCA
from sklearn.preprocessing import StandardScaler
from EEG_Encoder_ViT import EEG_ViT_models, load_pretrained_transformer
from timm.models.vision_transformer import Attention, Mlp
from DiT_model import DiT_models


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
# 把原始的高维时序信号压缩成低维特征向量（embedding），再通过逆变换恢复信号
class PCAEmbedder(nn.Module):
    def __init__(self, segment_size, hidden_size, num_components=19):
        super().__init__()
        self.segment_size = segment_size # 信号序列每段长度
        self.num_components = num_components # PCA 提取的主成分数，压缩维度
        self.hidden_size = hidden_size # 输出隐藏层维度
        self.linear = nn.Linear(num_components, hidden_size)
    
    def pca_encoder(self, data):
        # 将信号分段
        num_channels, num_timepoints = data.shape
        num_segments = num_timepoints // self.segment_size

        # 存储分段后的信号
        segmented_signals = []

        for segment in range(num_segments):
            start = segment * self.segment_size
            end = start + self.segment_size
            signal_segment = data[:, start:end]
            segmented_signals.append(signal_segment)
        
        combined_signal = np.concatenate(segmented_signals, axis=0) # 在通道维度拼接
        # 对每个“样本维度”进行标准化。.T 因为 StandardScaler 默认在第 0 维做标准化。标准化后每个通道零均值、单位方差。
        scaler = StandardScaler()
        combined_signal = scaler.fit_transform(combined_signal.T).T
        # 每个样本（信号片段）被压缩为 num_components 维特征。
        pca = IncrementalPCA(n_components=self.num_components)
        pca_result = pca.fit_transform(combined_signal)

        return pca_result, pca, scaler
    
    def batch_pca_encoder(self, batch_data):
        # 对每个 batch 的数据进行 PCA 编码
        batch_size, num_channels, num_timepoints = batch_data.shape
        pca_results = []
        pca_models = []
        scalers = []
        for i in range(batch_size):
            pca_result, pca, scaler = self.pca_encoder(batch_data[i].cpu().numpy())
            pca_results.append(pca_result)
            pca_models.append(pca)
            scalers.append(scaler)
        pca_results = np.stack(pca_results)
        return torch.tensor(pca_results, dtype=torch.float32).to(batch_data.device), pca_models, scalers
    
    def inv_pca_decoder(self, pca_result, pca, scaler, num_timepoints, num_channels):
        # PCA 逆变换
        reconstructed_combined_signal = pca.inverse_transform(pca_result)
        # 反标准化
        reconstructed_combined_signal = scaler.inverse_transform(reconstructed_combined_signal.T).T

        num_segments = num_timepoints // self.segment_size
        # 将恢复的信号按原来的排布拆开，变回原始形状
        reconstructed_signals = []
        for segment in range(num_segments):
            start = segment * num_channels
            end = start + num_channels
            reconstructed_signals.append(reconstructed_combined_signal[start:end, :])

        reconstructed_signal_full = np.concatenate(reconstructed_signals, axis=1)
        return reconstructed_signal_full
    
    def batch_inv_pca_decoder(self, batch_pca_result, pca_models, scalers, num_timepoints, num_channels):
        # 对每个 batch 的数据进行逆 PCA 解码
        batch_size = batch_pca_result.shape[0]
        reconstructed_signals = []
        for i in range(batch_size):
            reconstructed_signal = self.inv_pca_decoder(batch_pca_result[i].detach().cpu().numpy(), pca_models[i], scalers[i], num_timepoints, num_channels)
            reconstructed_signals.append(reconstructed_signal)
        reconstructed_signals = np.stack(reconstructed_signals)
        return torch.tensor(reconstructed_signals, dtype=torch.float32).to(batch_pca_result.device)

class TokenEmbedder(nn.Module):
    def __init__(self, hidden_size, token_dim):
        super().__init__()
        self.linear = nn.Linear(token_dim, hidden_size)

    def forward(self, x):
        return self.linear(x)

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb

class EEG_ViT_Embedder(nn.Module):
    def __init__(self, Encoder_type, in_channels, hidden_size, patch_size, signal_length, dropout_prob, pretrain_vit_path=None):
        # 接收EEG_ViT_Encoder的输出，将其转化为DiT的条件嵌入
        super().__init__()
        self.vit_encoder = EEG_ViT_models[Encoder_type](in_channels=in_channels, patch_size=patch_size, signal_length=signal_length)
        if pretrain_vit_path is not None:
            self.vit_encoder = load_pretrained_transformer(self.vit_encoder, pretrain_vit_path)
            print('EEG_ViT loaded from:', pretrain_vit_path)
        # 通过一个全连接层线性映射到目标维度（DiT 的 hidden_size）
        self.mapping = nn.Linear(512, hidden_size) # small模型需要改成256
        # 考虑classifier-free guidance
        self.dropout_prob = dropout_prob

    def forward(self, x):
        x = self.vit_encoder(x)
        x = self.mapping(x)
        return x
    
    def forward_with_cfg(self, x, train=True):
        x = self.vit_encoder(x)
        x = self.mapping(x)
        # 样本丢弃
        if train and self.dropout_prob > 0:
            drop_mask = torch.rand(x.shape[0], device=x.device) < self.dropout_prob
            x[drop_mask] = nn.Parameter(torch.zeros_like(x[drop_mask])) # 将部分 token 置零
        return x

class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x
    
class FinalLayer(nn.Module):
    def __init__(self, hidden_size, token_size):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
        self.linear = nn.Linear(hidden_size, token_size * 2)
    
    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x
    
class EEG_DiT(nn.Module):
    def __init__(self, input_size=800, in_channels=19, segment_size=200, Encoder_type='EEG_ViT_medium', token_size=20, hidden_size=768, depth=12, num_heads=12, mlp_ratio=4.0, learn_sigma=True, pretrain_vit_path=None):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.input_size = input_size
        self.in_channels = in_channels
        self.token_size = token_size
        self.segment_size = segment_size
        self.num_heads = num_heads
        # 改变了 x_embedder 和 y_embedder，以契合 EEG
        # 将输入的 PCA 特征 token 从维度 token_size 映射到 hidden_size
        self.x_embedder = TokenEmbedder(hidden_size, token_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = EEG_ViT_Embedder(Encoder_type, in_channels, hidden_size, segment_size, input_size, 0, pretrain_vit_path)
        # num_patches = 570 # PCA主成分
        num_patches = in_channels * (input_size // segment_size)

        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, token_size)
        self.initialize_weights()
    
    def initialize_weights(self):
        # Initialize weights
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_1d_sincos_pos_embed(self.pos_embed.shape[-1], np.arange(self.pos_embed.shape[1]))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize vit_encoder and mapping in EEG_ViT_Embedder
        for module in self.y_embedder.vit_encoder.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        nn.init.xavier_uniform_(self.y_embedder.mapping.weight)
        if self.y_embedder.mapping.bias is not None:
            nn.init.constant_(self.y_embedder.mapping.bias, 0)


        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

    def ckpt_wrapper(self, module):
        def ckpt_forward(*inputs):
            outputs = module(*inputs)
            return outputs
        return ckpt_forward
    
    def unpatchify(self, x):
        "x: (N, T, 20*2)"
        c = self.token_size
        num_tokens = self.in_channels * (self.input_size // self.segment_size)
        # 将 x 按前后拆分成两个 [N, T, 20]
        x1, x2 = x.split(c, dim=2)
        # 将 x1 和 x2 在第一个维度上进行拼接
        x = torch.cat((x1, x2), dim=1)
        return x
    
    def forward(self, x, t, y):
        "x: (N, channels*segments, PCA_dim), t: (N,), y: (N, 62, 800)"
        x = self.x_embedder(x)
        x = x + self.pos_embed   # (N, T, D) T: 248=62x4
        t = self.t_embedder(t)                    # (N, D)
        # # 输入原始信号作为条件
        # y = self.y_embedder(y)                    # (N, D)
        # 输入原始信号+两种增强信号作为条件
        y1, y2, y3 = torch.chunk(y, 3, dim=1)     # (N, 58, 800) each
    
        # # 分别经过 y_embedder
        y1 = self.y_embedder(y1)                  # (N, D)
        y2 = self.y_embedder(y2)                  # (N, D)
        y3 = self.y_embedder(y3)                  # (N, D)
        
        # 将得到的 token 平均
        y = (y1 + y2 + y3) / 3                    # (N, D)

        c = t + y
        for block in self.blocks:
            x = torch.utils.checkpoint.checkpoint(self.ckpt_wrapper(block), x, c, use_reentrant=False)  # (N, T, D)
        x = self.final_layer(x, c)                   # (N, T, 40)
        x = self.unpatchify(x)                       # (N, T, 20, 2)
        return x

    def forward_with_cfg(self, x, t, y, cfg_scale):
        """
        Forward pass with classifier-free guidance.
        """
        # 将输入数据分为两部分：有条件的和无条件的
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)

        # 调用 forward 方法进行前向传播
        model_out = self.forward(combined, t, y)

        # 根据 cfg_scale 调整生成结果
        eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)

        return torch.cat([eps, rest], dim=1)

#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb
# EEG 使用一维顺序就好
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

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb

def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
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

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb

def load_pretrain_dit(model, pretrain_path, device):
    # pretrain_dit模型加载
    pretrain_dit = DiT_models['DiT-XL/2'](input_size=32).to(device)
    checkpoint = torch.load(pretrain_path, map_location=lambda storage, loc: storage)
    if "ema" in checkpoint:  # supports checkpoints from train.py
        checkpoint = checkpoint["ema"]
    pretrain_dit.load_state_dict(checkpoint)
    model.blocks = pretrain_dit.blocks
    print('DiT loaded from:', pretrain_path)
    model = model.to(device)
    return model

def EEG_DiT_small(**kwargs):
    return EEG_DiT(token_size=40, hidden_size=256, depth=6, num_heads=4, **kwargs)

def EEG_DiT_medium(**kwargs):
    return EEG_DiT(token_size=40, hidden_size=512, depth=6, num_heads=8, **kwargs)

def EEG_DiT_large(**kwargs):
    return EEG_DiT(token_size=20, hidden_size=512, depth=8, num_heads=8, **kwargs) # pca change

def EEG_DiT_large_noPCA(**kwargs):
    return EEG_DiT(token_size=200, hidden_size=512, depth=8, num_heads=8, **kwargs)

def EEG_DiT_huge(**kwargs):
    return EEG_DiT(token_size=40, hidden_size=768, depth=12, num_heads=12, **kwargs)

EEG_DiT_models = {
    'EEG_DiT_small': EEG_DiT_small, 'EEG_DiT_medium': EEG_DiT_medium, 'EEG_DiT_large': EEG_DiT_large, 'EEG_DiT_huge': EEG_DiT_huge,
    'EEG_DiT_large_noPCA': EEG_DiT_large_noPCA
}

if __name__ == '__main__':
    # x0 = torch.randn(8, 62, 800)
    # t = torch.randint(0, 1000, (8,)).float()
    # y = torch.randn(8, 62, 800)
    x0 = torch.randn(8, 16, 2000)
    t = torch.randint(0, 1000, (8,)).float()
    y = torch.randn(8, 48, 2000)

    dit_path = '../pretrains/DiT/DiT-XL-2-256x256.pt'
    vit_path = '../pretrains/ViT'
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # model = EEG_DiT(input_size=800, in_channels=62, segment_size=200, hidden_size=1152, depth=28, num_heads=16, mlp_ratio=4.0, learn_sigma=True, pretrain_vit_path=vit_path)
    # model = load_pretrain_dit(model, dit_path, device)
    model = EEG_DiT_models['EEG_DiT_medium'](input_size=2000, in_channels=16, segment_size=200, Encoder_type='EEG_ViT_medium')
    model = model.to(device)

    # 打印模型的总参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型的总参数量: {total_params}")

    # 打印transformer部分的参数量
    transformer_params = sum(p.numel() for p in model.y_embedder.vit_encoder.transformer.parameters())
    print(f"transformer部分的参数量: {transformer_params}")

    Encoder = PCAEmbedder(segment_size=200, hidden_size=1152, num_components=20)
    x, pca_models, scalers = Encoder.batch_pca_encoder(x0)
    print('x:', x.shape)

    time_embedder = TimestepEmbedder(hidden_size=768)
    t_emb = time_embedder(t)
    print('t:', t_emb.shape)
    
    x = x.to(device)
    t = t.to(device)
    y = y.to(device)
    output = model(x, t, y)
    print(output.shape)

    mean, _ = torch.chunk(output, 2, dim=1)
    output = Encoder.batch_inv_pca_decoder(mean, pca_models, scalers, 2000, 16)
    print(output.shape)