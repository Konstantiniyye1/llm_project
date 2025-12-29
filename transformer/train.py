import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import time
import os
from tqdm import tqdm
from config import *
from data_utils import TranslationDataset, get_collate_fn
from tokenizer_utils import load_tokenizers
from model import Transformer
from utils import EarlyStopping

def train_epoch(model, dataloader, optimizer, criterion, clip, device):
    """训练一个epoch"""
    model.train()
    epoch_loss = 0
    
    for src, trg in tqdm(dataloader, desc="训练中", leave=False):
        src, trg = src.to(device), trg.to(device)
        trg_input = trg[:, :-1]
        trg_label = trg[:, 1:]
        
        optimizer.zero_grad()
        output = model(src, trg_input)
        
        output_dim = output.shape[-1]
        output = output.contiguous().view(-1, output_dim)
        trg_label = trg_label.contiguous().view(-1)
        
        loss = criterion(output, trg_label)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        epoch_loss += loss.item()
        
    return epoch_loss / len(dataloader)

def evaluate(model, dataloader, criterion, device):
    """评估模型"""
    model.eval()
    epoch_loss = 0
    with torch.no_grad():
        for src, trg in dataloader:
            src, trg = src.to(device), trg.to(device)
            trg_input = trg[:, :-1]
            trg_label = trg[:, 1:]
            output = model(src, trg_input)
            output_dim = output.shape[-1]
            output = output.contiguous().view(-1, output_dim)
            trg_label = trg_label.contiguous().view(-1)
            loss = criterion(output, trg_label)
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
    model = Transformer(
        src_vocab_size=tokenizer_info['src_vocab_size'],
        trg_vocab_size=tokenizer_info['trg_vocab_size'],
        src_pad_idx=tokenizer_info['src_pad_idx'],
        trg_pad_idx=tokenizer_info['trg_pad_idx'],
        d_model=config['d_model'],
        num_layers=config['n_layers'],
        num_heads=config['n_heads'],
        d_ff=config['d_model'] * 4,
        dropout=config['dropout'],
        max_len=config.get('max_len', 200),
        norm_method=config['norm_method'],
        pos_mode=config['pos_mode']
    ).to(device)

    # 初始化权重
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    # 优化器和损失函数
    optimizer = optim.AdamW(model.parameters(), lr=config['lr'], betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer_info['trg_pad_idx'], label_smoothing=0.1)

    # 早停机制
    save_dir = os.path.join(CURRENT_DIR, "checkpoints", exp_name)
    best_model_path = os.path.join(save_dir, "best_model.pt")
    early_stopping = EarlyStopping(patience=5, save_path=best_model_path)

    # 训练循环
    start_time = time.time()
    for epoch in range(config['epochs']):
        train_loss = train_epoch(model, train_dl, optimizer, criterion, 1.0, device)
        
        if valid_dl:
            val_loss = evaluate(model, valid_dl, criterion, device)
            print(f"[{exp_name}] Epoch {epoch+1:02} | 训练损失: {train_loss:.4f} | 验证损失: {val_loss:.4f}")
            early_stopping(val_loss, model)
            if early_stopping.early_stop:
                print(f"早停于第 {epoch+1} 轮")
                break
        else:
            print(f"[{exp_name}] Epoch {epoch+1:02} | 训练损失: {train_loss:.4f}")
            torch.save(model.state_dict(), best_model_path)

    total_mins = int((time.time() - start_time) / 60)
    print(f"实验 {exp_name} 完成，耗时 {total_mins} 分钟")