import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import os
from tqdm import tqdm

class EarlyStopping:
    """早停机制"""
    def __init__(self, patience=8, min_delta=0.0, save_path='best_model.pt'):
        self.patience = patience
        self.min_delta = min_delta
        self.save_path = save_path
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model)
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        torch.save(model.state_dict(), self.save_path)

def manual_detokenize(text):
    """手动去标记化"""
    text = text.replace(" ##", "").replace("##", "")
    text = text.replace("ĠĠĠĠĠĠĠĠĠĠĠĠĠĠĠĠ", "")
    import re
    text = re.sub(r'\s+([.,!?;:])', r'\1', text)
    return text.strip()

def greedy_decode(model, src, src_mask, max_len, start_symbol, end_symbol, device):
    """贪婪解码"""
    model.eval()
    
    with torch.no_grad():
        # 计算源序列长度
        src_lengths = (src != model.src_pad_idx).sum(dim=1)
        
        # 编码器前向传播
        encoder_outputs, hidden, cell = model.encoder(src, src_lengths)
        
        # 创建源语言mask
        src_mask = model.create_src_mask(src)
        
        # 初始化第一个输入
        trg_indexes = [start_symbol]
        
        for i in range(max_len):
            trg_tensor = torch.LongTensor([trg_indexes[-1]]).to(device)
            
            with torch.no_grad():
                output, hidden, cell, attention_weights = model.decoder(
                    trg_tensor, encoder_outputs, hidden, cell, src_mask)
            
            pred_token = output.argmax(1).item()
            trg_indexes.append(pred_token)
            
            if pred_token == end_symbol:
                break
        
        return torch.tensor(trg_indexes).to(device)

def beam_search_decode(model, src, src_mask, max_len, start_symbol, end_symbol, device, beam_size=5):
    """束搜索解码"""
    model.eval()
    
    with torch.no_grad():
        # 计算源序列长度
        src_lengths = (src != model.src_pad_idx).sum(dim=1)
        
        # 编码器前向传播
        encoder_outputs, hidden, cell = model.encoder(src, src_lengths)
        
        # 创建源语言mask
        src_mask = model.create_src_mask(src)
        
        # 初始化束
        start_token = torch.LongTensor([start_symbol]).to(device)
        
        # 初始隐藏状态需要扩展到beam_size
        batch_size = src.size(0)
        hidden = hidden.repeat(1, beam_size, 1)
        cell = cell.repeat(1, beam_size, 1)
        encoder_outputs = encoder_outputs.repeat(beam_size, 1, 1)
        src_mask = src_mask.repeat(beam_size, 1)
        
        # 初始束
        beams = [{
            'sequence': [start_symbol],
            'score': 0.0,
            'hidden': hidden,
            'cell': cell
        }]
        
        completed_beams = []
        
        for step in range(max_len):
            new_beams = []
            
            for beam in beams:
                # 如果序列已经以结束标记结尾，则添加到完成列表
                if beam['sequence'][-1] == end_symbol:
                    completed_beams.append(beam)
                    continue
                
                # 准备输入
                input_token = torch.LongTensor([beam['sequence'][-1]]).to(device)
                
                # 解码下一步 - 修复维度问题
                # 使用当前beam的隐藏状态，但只取第一个样本的编码器输出
                current_hidden = beam['hidden']
                current_cell = beam['cell']
                
                # 确保输入token的维度与隐藏状态匹配
                input_token_expanded = input_token.unsqueeze(0)  # [1, 1]
                
                output, new_hidden, new_cell, attention_weights = model.decoder(
                    input_token_expanded.squeeze(0),  # 恢复原始维度
                    encoder_outputs[:1],  # 只使用第一个样本的编码器输出
                    current_hidden[:, :1, :],  # 只取第一个beam的隐藏状态
                    current_cell[:, :1, :],  # 只取第一个beam的细胞状态
                    src_mask[:1]  # 只使用第一个样本的mask
                )
                
                # 获取log概率
                log_probs = F.log_softmax(output, dim=1)
                topk_probs, topk_indices = torch.topk(log_probs, beam_size, dim=1)
                
                for i in range(beam_size):
                    token = topk_indices[0, i].item()
                    score = beam['score'] + topk_probs[0, i].item()
                    
                    new_sequence = beam['sequence'] + [token]
                    
                    # 扩展隐藏状态到所有beam
                    new_hidden_expanded = new_hidden.repeat(1, beam_size, 1)
                    new_cell_expanded = new_cell.repeat(1, beam_size, 1)
                    
                    new_beams.append({
                        'sequence': new_sequence,
                        'score': score,
                        'hidden': new_hidden_expanded,
                        'cell': new_cell_expanded
                    })
            
            # 如果没有新的beam，跳出循环
            if not new_beams:
                break
                
            # 选择得分最高的beam_size个序列
            new_beams.sort(key=lambda x: x['score'], reverse=True)
            beams = new_beams[:beam_size]
            
            # 检查是否所有序列都已完成
            if all(beam['sequence'][-1] == end_symbol for beam in beams):
                completed_beams.extend(beams)
                break
        
        # 合并已完成和未完成的序列
        all_beams = completed_beams + beams
        if not all_beams:
            all_beams = beams
            
        # 按得分排序
        all_beams.sort(key=lambda x: x['score'], reverse=True)
        
        # 返回得分最高的序列
        best_beam = all_beams[0] if all_beams else {'sequence': [start_symbol, end_symbol]}
        return torch.tensor(best_beam['sequence']).to(device)