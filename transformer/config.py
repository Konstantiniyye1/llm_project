import os
import torch

# 路径配置
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(CURRENT_DIR, 'data')

# 数据文件
TRAIN_FILE_NAME = "train_100k.jsonl"

# Tokenizer文件路径
TOKENIZER_ZH = os.path.join(DATA_DIR, 'tokenizer_zh_T.json')
TOKENIZER_EN = os.path.join(DATA_DIR, 'tokenizer_en_T.json')

# 预处理数据文件路径
TRAIN_OUT = os.path.join(DATA_DIR, 'train_data_tokenized_T.jsonl')
VALID_OUT = os.path.join(DATA_DIR, 'valid_tokenized_T.jsonl')
TEST_OUT = os.path.join(DATA_DIR, 'test_tokenized_T.jsonl')

# 特殊标记
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]

# 模型默认配置
BASE_CONFIG = {
    'd_model': 512,
    'n_layers': 6,
    'n_heads': 8,
    'dropout': 0.5,
    'norm_method': 'layer_norm',
    'pos_mode': 'absolute',
    'batch_size': 64,
    'lr': 0.0001,
    'epochs': 200,
    'max_len': 200
}

# 设备配置
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'