import os
import argparse
import json
from config import *
from data_utils import load_jsonl_data, clean_text
from tokenizer_utils import load_tokenizer
from train import train_model
from evaluate import evaluate_model

def preprocess_data():
    """预处理数据：使用T5分词器"""
    print("开始数据预处理...")
    
    # 创建数据目录
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # 加载原始数据
    train_data = load_jsonl_data(os.path.join(DATA_DIR, TRAIN_FILE))
    valid_data = load_jsonl_data(os.path.join(DATA_DIR, VALID_FILE))
    test_data = load_jsonl_data(os.path.join(DATA_DIR, TEST_FILE))
    
    print(f"原始数据统计: 训练集 {len(train_data)} 条, 验证集 {len(valid_data)} 条, 测试集 {len(test_data)} 条")
    
    # 加载T5分词器
    tokenizer_info = load_tokenizer()
    tokenizer = tokenizer_info['tokenizer']
    
    # 检查T5的特殊标记
    print(f"Tokenizer特殊标记:")
    print(f"pad_token: {tokenizer.pad_token}, pad_token_id: {tokenizer.pad_token_id}")
    print(f"bos_token: {tokenizer.bos_token}, bos_token_id: {tokenizer.bos_token_id}")
    print(f"eos_token: {tokenizer.eos_token}, eos_token_id: {tokenizer.eos_token_id}")
    
    def save_tokenized_data(data, output_file):
        count = 0
        with open(output_file, 'w', encoding='utf-8') as f:
            for item in data:
                try:
                    # 源语言（中文）直接分词
                    src_ids = tokenizer.encode(item['zh'], add_special_tokens=False)
                    
                    # 目标语言（英文） - T5不需要BOS标记，只需要EOS
                    trg_text = item['en']
                    trg_ids = tokenizer.encode(trg_text, add_special_tokens=False)
                    
                    # 添加EOS标记（T5使用EOS作为序列结束）
                    trg_ids = trg_ids + [tokenizer.eos_token_id]
                    
                    # 确保编码结果有效
                    if src_ids and trg_ids:
                        f.write(json.dumps({
                            "zh_ids": src_ids, 
                            "en_ids": trg_ids
                        }, ensure_ascii=False) + '\n')
                        count += 1
                    else:
                        print(f"警告: 跳过空编码的样本: {item}")
                except Exception as e:
                    print(f"处理样本时出错: {item}, 错误: {e}")
        
        return count
    
    # 保存处理后的数据并统计
    train_count = save_tokenized_data(train_data, TRAIN_TOKENIZED)
    valid_count = save_tokenized_data(valid_data, VALID_TOKENIZED)
    test_count = save_tokenized_data(test_data, TEST_TOKENIZED)
    
    print(f"数据预处理完成: 训练集 {train_count} 条, 验证集 {valid_count} 条, 测试集 {test_count} 条")
    
def main():
    """主程序入口"""
    parser = argparse.ArgumentParser(description="T5机器翻译系统")
    parser.add_argument('--mode', choices=['preprocess', 'train', 'evaluate', 'all'], default='all', help='运行模式')
    args = parser.parse_args()
    
    os.makedirs(os.path.join(CURRENT_DIR, 'models'), exist_ok=True)
    os.makedirs(os.path.join(CURRENT_DIR, 'results'), exist_ok=True)
    
    if args.mode in ['preprocess', 'all']:
        preprocess_data()
    
    if args.mode in ['train', 'all']:
        train_model()
    
    if args.mode in ['evaluate', 'all']:
        evaluate_model()

if __name__ == "__main__":
    main()