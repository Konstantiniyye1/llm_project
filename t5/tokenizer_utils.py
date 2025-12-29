from transformers import T5Tokenizer
from config import *

def load_tokenizer():
    """加载T5预训练分词器"""
    tokenizer = T5Tokenizer.from_pretrained(
        "./models/t5-large",  # 修改为本地路径
        model_max_length=BASE_CONFIG['max_len'],
        local_files_only=True  # 添加这个参数确保只使用本地文件
    )
    
    # 获取特殊标记ID
    return {
        'tokenizer': tokenizer,
        'pad_idx': tokenizer.pad_token_id,
        'bos_idx': tokenizer.bos_token_id,
        'eos_idx': tokenizer.eos_token_id,
        'vocab_size': tokenizer.vocab_size
    }