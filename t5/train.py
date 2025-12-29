import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from config import *
from data_utils import TranslationDataset, get_collate_fn
from tokenizer_utils import load_tokenizer
from model import T5Translator

def train_model():
    """训练T5翻译模型"""
    print(f"开始训练T5模型 ({BASE_CONFIG['model_name']})...")
    
    # 加载tokenizer
    tokenizer_info = load_tokenizer()
    pad_idx = tokenizer_info['pad_idx']
    
    # 准备数据
    train_ds = TranslationDataset(TRAIN_TOKENIZED)
    train_dl = DataLoader(
        train_ds, 
        batch_size=BASE_CONFIG['batch_size'], 
        shuffle=True, 
        collate_fn=get_collate_fn(pad_idx)
    )
    
    # 初始化模型
    model = T5Translator()
    model.model.to(DEVICE)
    optimizer = optim.AdamW(model.model.parameters(), lr=BASE_CONFIG['lr'])
    
    # 训练循环
    for epoch in range(BASE_CONFIG['epochs']):
        model.model.train()
        epoch_loss = 0
        
        for src, trg in tqdm(train_dl, desc=f"Epoch {epoch+1}/{BASE_CONFIG['epochs']}"):
            src, trg = src.to(DEVICE), trg.to(DEVICE)
            
            # T5训练：输入是源语言，标签是目标语言
            # T5会自动处理decoder_input_ids的生成
            outputs = model.model(
                input_ids=src,      # 源语言输入
                labels=trg          # 目标语言作为标签
            )
            
            loss = outputs.loss
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), BASE_CONFIG['gradient_clip'])
            
            optimizer.step()
            optimizer.zero_grad()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(train_dl)
        print(f"Epoch {epoch+1} | Loss: {avg_loss:.4f}")
        
        # 每轮结束后可以保存检查点
        checkpoint_path = os.path.join(CURRENT_DIR, 'models', f't5_checkpoint_epoch_{epoch+1}.pt')
        torch.save(model.model.state_dict(), checkpoint_path)
        print(f"检查点已保存至: {checkpoint_path}")
    
    # 保存最终模型
    model_path = os.path.join(CURRENT_DIR, 'models', 't5_translator.pt')
    torch.save(model.model.state_dict(), model_path)
    print(f"最终模型已保存至: {model_path}")