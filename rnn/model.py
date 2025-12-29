import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random
from config import *

class Attention(nn.Module):
    """注意力机制模块"""
    def __init__(self, hidden_dim, attention_type='additive'):
        super(Attention, self).__init__()
        self.attention_type = attention_type
        self.hidden_dim = hidden_dim
        
        if attention_type == 'additive':
            # Bahdanau注意力 (加性注意力)
            self.W = nn.Linear(hidden_dim, hidden_dim)
            self.V = nn.Linear(hidden_dim, 1)
        elif attention_type == 'multiplicative':
            # Luong注意力 (乘性注意力)
            self.W = nn.Linear(hidden_dim, hidden_dim)
        elif attention_type == 'dot':
            # 点积注意力
            pass
        else:
            raise ValueError("Attention type must be 'additive', 'multiplicative', or 'dot'")
    
    def forward(self, decoder_hidden, encoder_outputs, src_mask=None):
        """
        decoder_hidden: [batch_size, hidden_dim]
        encoder_outputs: [batch_size, src_len, hidden_dim]
        src_mask: [batch_size, src_len]
        """
        batch_size, src_len, hidden_dim = encoder_outputs.shape
        
        if self.attention_type == 'dot':
            # 点积注意力
            decoder_hidden = decoder_hidden.unsqueeze(2)  # [batch_size, hidden_dim, 1]
            energy = torch.bmm(encoder_outputs, decoder_hidden).squeeze(2)  # [batch_size, src_len]
        
        elif self.attention_type == 'multiplicative':
            # 乘性注意力
            projected_hidden = self.W(decoder_hidden).unsqueeze(1)  # [batch_size, 1, hidden_dim]
            energy = torch.bmm(encoder_outputs, projected_hidden.transpose(1, 2)).squeeze(2)  # [batch_size, src_len]
        
        elif self.attention_type == 'additive':
            # 加性注意力
            decoder_hidden_expanded = decoder_hidden.unsqueeze(1).expand(-1, src_len, -1)  # [batch_size, src_len, hidden_dim]
            combined = torch.tanh(self.W(decoder_hidden_expanded + encoder_outputs))
            energy = self.V(combined).squeeze(2)  # [batch_size, src_len]
        
        # 应用mask
        if src_mask is not None:
            if src_mask.dim() == 3:
                src_mask = src_mask.squeeze(1)  # [batch_size, src_len]
            energy = energy.masked_fill(src_mask == 0, -1e10)
        
        # 计算注意力权重
        attention_weights = F.softmax(energy, dim=1)  # [batch_size, src_len]
        
        # 计算上下文向量
        attention_weights_3d = attention_weights.unsqueeze(1)  # [batch_size, 1, src_len]
        context = torch.bmm(attention_weights_3d, encoder_outputs)  # [batch_size, 1, hidden_dim]
        context = context.squeeze(1)  # [batch_size, hidden_dim]
        
        return context, attention_weights

class EncoderLSTM(nn.Module):
    """LSTM编码器"""
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout, bidirectional=False):
        super(EncoderLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, 
                           dropout=dropout if num_layers > 1 else 0,
                           bidirectional=bidirectional,
                           batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.bidirectional = bidirectional
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_directions = 2 if bidirectional else 1
        
        # 如果是双向LSTM，需要调整隐藏状态维度
        if bidirectional:
            self.hidden_dim = hidden_dim * 2
    
    def forward(self, src, src_lengths=None):
        # src: [batch_size, src_len]
        embedded = self.dropout(self.embedding(src))  # [batch_size, src_len, embedding_dim]
        
        # 如果提供了序列长度，使用pack_padded_sequence
        if src_lengths is not None:
            if src_lengths.is_cuda:
                src_lengths = src_lengths.cpu()
            src_lengths, sort_idx = src_lengths.sort(descending=True)
            embedded = embedded[sort_idx]
            src = src[sort_idx]
            
            packed_embedded = nn.utils.rnn.pack_padded_sequence(
                embedded, src_lengths, batch_first=True, enforce_sorted=True)
            
            packed_outputs, (hidden, cell) = self.lstm(packed_embedded)
            outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_outputs, batch_first=True)
            
            _, unsort_idx = sort_idx.sort()
            outputs = outputs[unsort_idx]
            hidden = hidden[:, unsort_idx]
            cell = cell[:, unsort_idx]
        else:
            outputs, (hidden, cell) = self.lstm(embedded)
        
        # 如果是双向LSTM，合并两个方向的输出
        if self.bidirectional:
            hidden_forward = hidden[0:self.num_layers]
            hidden_backward = hidden[self.num_layers:]
            hidden = torch.cat([hidden_forward, hidden_backward], dim=2)
            
            batch_size, seq_len, hidden_dim = outputs.shape
            outputs = outputs.view(batch_size, seq_len, 2, hidden_dim // 2)
            outputs = torch.cat([outputs[:, :, 0], outputs[:, :, 1]], dim=2)
        
        return outputs, hidden, cell

class DecoderLSTM(nn.Module):
    """LSTM解码器"""
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout, attention_type):
        super(DecoderLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.attention = Attention(hidden_dim, attention_type)
        
        # LSTM输入维度：embedding_dim + hidden_dim（上下文向量）
        self.lstm = nn.LSTM(embedding_dim + hidden_dim, hidden_dim, num_layers,
                           dropout=dropout if num_layers > 1 else 0,
                           batch_first=True)
        
        self.fc_out = nn.Linear(hidden_dim * 2, vocab_size)  # 输出和上下文连接
        self.dropout = nn.Dropout(dropout)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
    
    def forward(self, trg, encoder_outputs, hidden, cell, src_mask=None):
        # trg: [batch_size]  (当前时间步的输入)
        # encoder_outputs: [batch_size, src_len, hidden_dim]
        # hidden: [num_layers, batch_size, hidden_dim]
        # cell: [num_layers, batch_size, hidden_dim]
        
        trg = trg.unsqueeze(1)  # [batch_size, 1]
        
        # 嵌入层
        embedded = self.dropout(self.embedding(trg))  # [batch_size, 1, embedding_dim]
        
        # 使用最后一层的隐藏状态进行注意力计算
        decoder_hidden = hidden[-1]  # [batch_size, hidden_dim]
        
        # 计算注意力上下文向量
        context, attention_weights = self.attention(decoder_hidden, encoder_outputs, src_mask)
        context = context.unsqueeze(1)  # [batch_size, 1, hidden_dim]
        
        # 将输入嵌入和上下文向量连接
        lstm_input = torch.cat((embedded, context), dim=2)  # [batch_size, 1, embedding_dim + hidden_dim]
        
        # LSTM前向传播
        output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))
        
        # 将LSTM输出和上下文向量连接
        output = torch.cat((output.squeeze(1), context.squeeze(1)), dim=1)  # [batch_size, hidden_dim * 2]
        
        # 全连接层输出
        prediction = self.fc_out(output)  # [batch_size, vocab_size]
        
        return prediction, hidden, cell, attention_weights

class Seq2SeqLSTM(nn.Module):
    """完整的Seq2Seq LSTM模型"""
    def __init__(self, encoder, decoder, src_pad_idx, trg_pad_idx, device):
        super(Seq2SeqLSTM, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_pad_idx = src_pad_idx
        self.trg_pad_idx = trg_pad_idx
        self.device = device
    
    def create_src_mask(self, src):
        # src: [batch_size, src_len]
        mask = (src != self.src_pad_idx).float()  # [batch_size, src_len]
        return mask
    
    def create_trg_mask(self, trg):
        trg_len = trg.shape[1]
        trg_mask = torch.tril(torch.ones(trg_len, trg_len)).to(self.device)
        return trg_mask
    
    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        # src: [batch_size, src_len]
        # trg: [batch_size, trg_len]
        
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.fc_out.out_features
        
        # 创建输出张量
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        
        # 计算源序列长度
        src_lengths = (src != self.src_pad_idx).sum(dim=1)
        
        # 编码器前向传播
        encoder_outputs, hidden, cell = self.encoder(src, src_lengths)
        
        # 创建源语言mask
        src_mask = self.create_src_mask(src)  # [batch_size, src_len]
        
        # 第一个输入是<sos>标记
        input = trg[:, 0]  # [batch_size]
        
        for t in range(1, trg_len):
            # 解码器前向传播
            output, hidden, cell, attention_weights = self.decoder(
                input, encoder_outputs, hidden, cell, src_mask)
            
            # 存储输出
            outputs[:, t] = output
            
            # 决定是否使用teacher forcing
            teacher_force = random.random() < teacher_forcing_ratio
            
            # 获取下一个输入
            top1 = output.argmax(1)  # [batch_size]
            input = trg[:, t] if teacher_force else top1
        
        return outputs

def make_model(src_vocab_size, trg_vocab_size, src_pad_idx, trg_pad_idx, config, device):
    """创建LSTM模型"""
    encoder = EncoderLSTM(
        vocab_size=src_vocab_size,
        embedding_dim=config['embedding_dim'],
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        dropout=config['dropout'],
        bidirectional=config.get('bidirectional', False)
    )
    
    decoder = DecoderLSTM(
        vocab_size=trg_vocab_size,
        embedding_dim=config['embedding_dim'],
        hidden_dim=encoder.hidden_dim,  # 使用编码器调整后的hidden_dim
        num_layers=config['num_layers'],
        dropout=config['dropout'],
        attention_type=config.get('attention_type', 'additive')
    )
    
    model = Seq2SeqLSTM(encoder, decoder, src_pad_idx, trg_pad_idx, device)
    
    # 初始化权重
    def init_weights(m):
        for name, param in m.named_parameters():
            if 'weight' in name:
                nn.init.normal_(param.data, mean=0, std=0.01)
            else:
                nn.init.constant_(param.data, 0)
    
    model.apply(init_weights)
    
    return model.to(device)