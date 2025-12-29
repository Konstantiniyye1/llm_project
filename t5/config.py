import os
import torch

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(CURRENT_DIR, 'data')

# 数据文件
TRAIN_FILE = "train_100k.jsonl"
VALID_FILE = "valid.jsonl"
TEST_FILE = "test.jsonl"

# 预处理数据文件
TRAIN_TOKENIZED = os.path.join(DATA_DIR, 'train_tokenized.jsonl')
VALID_TOKENIZED = os.path.join(DATA_DIR, 'valid_tokenized.jsonl')
TEST_TOKENIZED = os.path.join(DATA_DIR, 'test_tokenized.jsonl')

# 模型配置
BASE_CONFIG = {
    'model_name': 't5-large',  # 已在本地下载
    'batch_size': 32,
    'lr': 1e-4,
    'epochs': 10,
    'max_len': 200,
    'warmup_steps': 1000,
    'gradient_clip': 1.0
}

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'