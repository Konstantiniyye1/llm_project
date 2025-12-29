import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from config import *

class RMSNorm(nn.Module):
    """RMSNorm归一化层"""
    def __init__(self, d_model, eps=1e-6):
        super(RMSNorm, self).__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight

class NormChooser(nn.Module):
    """归一化方法选择器"""
    def __init__(self, d_model, method='layer_norm'):
        super().__init__()
        if method == 'layer_norm':
            self.norm = nn.LayerNorm(d_model)
        elif method == 'rms_norm':
            self.norm = RMSNorm(d_model)
        else:
            raise ValueError("归一化方法必须是 'layer_norm' 或 'rms_norm'")

    def forward(self, x):
        return self.norm(x)

class PositionEmbedding(nn.Module):
    """位置编码模块"""
    def __init__(self, d_model, max_len=5000, mode='absolute', rel_max_dist=16):
        super().__init__()
        self.mode = mode
        self.d_model = d_model
        self.rel_max_dist = rel_max_dist

        # 绝对位置编码
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('abs_pe', pe.unsqueeze(0))

        # 相对位置编码
        self.num_rel_bins = 2 * rel_max_dist + 1
        self.rel_embedding = nn.Embedding(self.num_rel_bins, d_model // 8)

    def get_absolute_pe(self, x):
        return self.abs_pe[:, :x.size(1), :]

    def get_relative_bias(self, query_len, key_len):
        range_q = torch.arange(query_len).unsqueeze(1)
        range_k = torch.arange(key_len).unsqueeze(0)
        rel_pos = range_q - range_k
        rel_pos = torch.clamp(rel_pos, -self.rel_max_dist, self.rel_max_dist)
        rel_pos_indices = rel_pos + self.rel_max_dist
        return rel_pos_indices.to(self.abs_pe.device)

    def forward(self, x):
        if self.mode in ['absolute', 'both']:
            x = x + self.get_absolute_pe(x)
        return x

class MultiHeadAttention(nn.Module):
    """多头注意力机制"""
    def __init__(self, d_model, num_heads, pos_module=None):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model必须能被num_heads整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.pos_module = pos_module

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.fc_out = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        batch_size = q.shape[0]
        
        Q = self.W_q(q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(k).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(v).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 相对位置编码
        if self.pos_module is not None and self.pos_module.mode in ['relative', 'both']:
            q_len, k_len = Q.size(-2), K.size(-2)
            rel_indices = self.pos_module.get_relative_bias(q_len, k_len)
            rel_bias = self.pos_module.rel_embedding(rel_indices)
            rel_scores = rel_bias.sum(dim=-1)
            scores = scores + rel_scores

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-1e20"))

        attention = F.softmax(scores, dim=-1)
        out = torch.matmul(attention, V)
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        return self.fc_out(out)

class EncoderLayer(nn.Module):
    """编码器层"""
    def __init__(self, d_model, num_heads, d_ff, pos_module, norm_method='layer_norm', dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.attention = MultiHeadAttention(d_model, num_heads, pos_module)
        self.norm1 = NormChooser(d_model, method=norm_method)
        self.norm2 = NormChooser(d_model, method=norm_method)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        norm_x = self.norm1(x)
        attn_out = self.attention(norm_x, norm_x, norm_x, mask)
        x = x + self.dropout(attn_out)
        
        norm_x = self.norm2(x)
        ffn_out = self.ffn(norm_x)
        x = x + self.dropout(ffn_out)
        
        return x

class DecoderLayer(nn.Module):
    """解码器层"""
    def __init__(self, d_model, num_heads, d_ff, pos_module, norm_method='layer_norm', dropout=0.1):
        super(DecoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, pos_module=pos_module)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, pos_module=None)
        self.norm1 = NormChooser(d_model, method=norm_method)
        self.norm2 = NormChooser(d_model, method=norm_method)
        self.norm3 = NormChooser(d_model, method=norm_method)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out, src_mask, trg_mask):
        norm_x = self.norm1(x)
        self_attn_out = self.self_attn(norm_x, norm_x, norm_x, trg_mask)
        x = x + self.dropout(self_attn_out)
        
        norm_x = self.norm2(x)
        cross_attn_out = self.cross_attn(norm_x, enc_out, enc_out, src_mask)
        x = x + self.dropout(cross_attn_out)
        
        norm_x = self.norm3(x)
        ffn_out = self.ffn(norm_x)
        x = x + self.dropout(ffn_out)
        
        return x

def make_src_mask(src, pad_idx):
    """创建源语言掩码"""
    src_mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)
    return src_mask

def make_trg_mask(trg, pad_idx):
    """创建目标语言掩码"""
    N, trg_len = trg.shape
    trg_pad_mask = (trg != pad_idx).unsqueeze(1).unsqueeze(2)
    trg_sub_mask = torch.triu(torch.ones((trg_len, trg_len), device=trg.device), diagonal=1).bool()
    trg_sub_mask = ~trg_sub_mask
    trg_mask = trg_pad_mask & trg_sub_mask
    return trg_mask

class Transformer(nn.Module):
    """完整的Transformer模型"""
    def __init__(
        self, 
        src_vocab_size, 
        trg_vocab_size, 
        src_pad_idx, 
        trg_pad_idx, 
        d_model=512, 
        num_layers=6, 
        num_heads=8, 
        d_ff=2048, 
        dropout=0.1, 
        max_len=100,
        norm_method='layer_norm',
        pos_mode='absolute'
    ):
        super(Transformer, self).__init__()
        
        self.src_pad_idx = src_pad_idx
        self.trg_pad_idx = trg_pad_idx
        self.d_model = d_model
        
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.trg_embedding = nn.Embedding(trg_vocab_size, d_model)
        self.pos_module = PositionEmbedding(d_model, max_len, mode=pos_mode)
        
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, self.pos_module, norm_method, dropout)
            for _ in range(num_layers)
        ])
        
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, self.pos_module, norm_method, dropout)
            for _ in range(num_layers)
        ])
        
        self.encoder_final_norm = NormChooser(d_model, norm_method).norm
        self.decoder_final_norm = NormChooser(d_model, norm_method).norm
        self.fc_out = nn.Linear(d_model, trg_vocab_size)
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src, src_mask):
        x = self.pos_module(self.src_embedding(src) * math.sqrt(self.d_model))
        x = self.dropout(x)
        
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
            
        return self.encoder_final_norm(x)

    def decode(self, trg, enc_out, src_mask, trg_mask):
        x = self.pos_module(self.trg_embedding(trg) * math.sqrt(self.d_model))
        x = self.dropout(x)
        
        for layer in self.decoder_layers:
            x = layer(x, enc_out, src_mask, trg_mask)
            
        return self.decoder_final_norm(x)

    def forward(self, src, trg):
        src_mask = make_src_mask(src, self.src_pad_idx)
        trg_mask = make_trg_mask(trg, self.trg_pad_idx)
        
        enc_out = self.encode(src, src_mask)
        dec_out = self.decode(trg, enc_out, src_mask, trg_mask)
        output = self.fc_out(dec_out)
        return output