import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import time
import os
from tqdm import tqdm
import random

from config import *
from data_utils import TranslationDataset, get_collate_fn
from tokenizer_utils import load_tokenizers
from model import make_model
from utils import EarlyStopping

def train_epoch(model, dataloader, optimizer, criterion, device, teacher_forcing_ratio):
    """训练一个epoch"""
    model.train()
    epoch_loss = 0
    
    for src, trg in tqdm(dataloader, desc="Training", leave=False):
        src, trg = src.to(device), trg.to(device)
        
        optimizer.zero_grad()
        output = model(src, trg, teacher_forcing_ratio)
        
        # 调整输出和目标形状以计算损失
        output_dim = output.shape[-1]
        output = output[:, 1:].contiguous().view(-1, output_dim)  # [batch_size*(trg_len-1), vocab_size]
        trg = trg[:, 1:].contiguous().view(-1)  # [batch_size*(trg_len-1)]
        
        loss = criterion(output, trg)
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        epoch_loss += loss.item()
        
    return epoch_loss / len(dataloader)

def evaluate(model, dataloader, criterion, device):
    """评估模型（不使用teacher forcing）"""
    model.eval()
    epoch_loss = 0
    
    with torch.no_grad():
        for src, trg in dataloader:
            src, trg = src.to(device), trg.to(device)
            output = model(src, trg, teacher_forcing_ratio=0)  # 不使用teacher forcing
            
            output_dim = output.shape[-1]
            output = output[:, 1:].contiguous().view(-1, output_dim)
            trg = trg[:, 1:].contiguous().view(-1)
            
            loss = criterion(output, trg)
            epoch_loss += loss.item()
    
    return epoch_loss / len(dataloader)

def run_experiment(exp_name, config):
    """运行单个实验"""
    device = torch.device(DEVICE)
    
    print(f"\n{'='*80}")
    print(f"实验: {exp_name}")
    print(f"配置: {config}")
    print(f"{'='*80}")

    # 加载tokenizer信息
    tokenizer_info = load_tokenizers()
    
    # 准备数据
    collate_fn = get_collate_fn(tokenizer_info['trg_pad_idx'])
    train_ds = TranslationDataset(TRAIN_OUT)
    train_dl = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True, collate_fn=collate_fn)
    
    valid_dl = None
    if os.path.exists(VALID_OUT):
        valid_ds = TranslationDataset(VALID_OUT)
        valid_dl = DataLoader(valid_ds, batch_size=config['batch_size'], shuffle=False, collate_fn=collate_fn)

    # 初始化模型
    model = make_model(
        src_vocab_size=tokenizer_info['src_vocab_size'],
        trg_vocab_size=tokenizer_info['trg_vocab_size'],
        src_pad_idx=tokenizer_info['src_pad_idx'],
        trg_pad_idx=tokenizer_info['trg_pad_idx'],
        config=config,
        device=device
    )

    # 打印模型参数数量
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型可训练参数数量: {total_params:,}")

    # 优化器和损失函数
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer_info['trg_pad_idx'])

    # 早停机制
    save_dir = os.path.join(CURRENT_DIR, "checkpoints", exp_name)
    os.makedirs(save_dir, exist_ok=True)
    best_model_path = os.path.join(save_dir, "best_model.pt")
    early_stopping = EarlyStopping(patience=5, save_path=best_model_path)

    # 训练循环
    start_time = time.time()
    train_losses = []
    val_losses = []
    
    for epoch in range(config['epochs']):
        # 动态调整teacher forcing ratio
        current_teacher_forcing = max(0.3, config['teacher_forcing_ratio'] * (0.98 ** epoch))
        
        train_loss = train_epoch(model, train_dl, optimizer, criterion, device, current_teacher_forcing)
        train_losses.append(train_loss)
        
        if valid_dl:
            val_loss = evaluate(model, valid_dl, criterion, device)
            val_losses.append(val_loss)
            
            print(f"[{exp_name}] Epoch {epoch+1:02} | "
                  f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                  f"TF Ratio: {current_teacher_forcing:.3f}")
            
            early_stopping(val_loss, model)
            if early_stopping.early_stop:
                print(f"早停于第 {epoch+1} 轮")
                break
        else:
            print(f"[{exp_name}] Epoch {epoch+1:02} | "
                  f"Train Loss: {train_loss:.4f} | TF Ratio: {current_teacher_forcing:.3f}")
            
            # 如果没有验证集，每个epoch都保存模型
            torch.save(model.state_dict(), best_model_path)

    total_mins = int((time.time() - start_time) / 60)
    print(f"实验 {exp_name} 完成，耗时 {total_mins} 分钟")
    
    # 保存训练历史
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses if valid_dl else [],
        'total_time': total_mins
    }
    
    history_path = os.path.join(save_dir, "training_history.json")
    with open(history_path, 'w') as f:
        import json
        json.dump(history, f)
    
    return history