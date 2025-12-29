import os
import torch

# 路径配置
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(CURRENT_DIR, 'data')

# 数据文件
TRAIN_FILE_NAME = "train_100k.jsonl"

# Tokenizer文件路径
TOKENIZER_ZH = os.path.join(DATA_DIR, 'tokenizer_zh_LSTM.json')
TOKENIZER_EN = os.path.join(DATA_DIR, 'tokenizer_en_LSTM.json')

# 预处理数据文件路径
TRAIN_OUT = os.path.join(DATA_DIR, 'train_data_tokenized_LSTM.jsonl')
VALID_OUT = os.path.join(DATA_DIR, 'valid_tokenized_LSTM.jsonl')
TEST_OUT = os.path.join(DATA_DIR, 'test_tokenized_LSTM.jsonl')

# 特殊标记
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]

# LSTM模型默认配置
BASE_CONFIG = {
    'embedding_dim': 256,
    'hidden_dim': 512,
    'num_layers': 1,
    'dropout': 0.5,
    'bidirectional': False,
    'attention_type': 'dot',  # 支持：additive, multiplicative, dot
    'teacher_forcing_ratio': 0.5,
    'decoding_strategy': 'beam',  # 支持：greedy, beam
    'beam_size': 3,
    'batch_size': 64,
    'lr': 0.001,
    'epochs': 50,
    'max_len': 200
}

# 设备配置
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'