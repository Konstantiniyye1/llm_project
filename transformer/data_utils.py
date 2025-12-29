import json
import os
import re
import unicodedata
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from config import *

def clean_text(text):
    """文本清洗：标准化Unicode字符并清理多余空格"""
    text = unicodedata.normalize('NFKC', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_jsonl_data(file_path):
    """加载JSONL格式的翻译数据，支持多种键名格式"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    data = []
    print(f"正在读取文件: {file_path}")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                
                # 支持多种键名格式
                en = item.get('english', item.get('en', item.get('English', ''))).strip()
                zh = item.get('chinese', item.get('zh', item.get('Chinese', ''))).strip()
                
                # 备用方案：直接获取前两个值
                if not en or not zh:
                    values = list(item.values())
                    if len(values) >= 2:
                        en = str(values[0]).strip()
                        zh = str(values[1]).strip()
                
                if en and zh:
                    data.append({'en': clean_text(en), 'zh': clean_text(zh)})
            except Exception as e:
                print(f"第 {i+1} 行解析错误: {e}")
                continue
    
    print(f"成功加载 {len(data)} 条有效数据")
    return data

class TranslationDataset(Dataset):
    """机器翻译数据集类"""
    def __init__(self, filepath):
        self.data = []
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"文件不存在: {filepath}")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        self.data.append(json.loads(line))
                    except:
                        continue

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return torch.tensor(item['zh_ids'], dtype=torch.long), \
               torch.tensor(item['en_ids'], dtype=torch.long)

def get_collate_fn(pad_idx):
    """获取数据批处理函数，用于填充序列"""
    def collate_fn(batch):
        src_batch, trg_batch = [], []
        for src_sample, trg_sample in batch:
            src_batch.append(src_sample)
            trg_batch.append(trg_sample)
        src_batch = pad_sequence(src_batch, padding_value=pad_idx, batch_first=True)
        trg_batch = pad_sequence(trg_batch, padding_value=pad_idx, batch_first=True)
        return src_batch, trg_batch
    return collate_fn