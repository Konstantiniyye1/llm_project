import os
import json
import argparse
from data_utils import load_jsonl_data, clean_text
from tokenizer_utils import train_tokenizer
from train import run_experiment
from evaluate import Evaluator
from config import *
import jieba

# 实验配置映射
EXPERIMENT_CONFIGS = {
    "baseline": {},
    "test": {'epochs': 1},
    "pos_relative": {'pos_mode': 'relative'},
    "norm_rms": {'norm_method': 'rms_norm'},
    "batch_32": {'batch_size': 32},
    "batch_128": {'batch_size': 128},
    "lr_e3": {'lr': 0.001},
    "lr_e5": {'lr': 0.00001},
    "model_min": {'d_model': 128, 'n_layers': 2, 'n_heads': 2},
    "model_small": {'d_model': 256, 'n_layers': 4, 'n_heads': 4},
    "model_large": {'d_model': 1024, 'n_layers': 8, 'n_heads': 8},
}

def preprocess_data():
    """数据预处理流程"""
    print("开始数据预处理...")
    
    # 定义数据文件路径
    train_file = os.path.join(DATA_DIR, "train_100k.jsonl")
    valid_file = os.path.join(DATA_DIR, "valid.jsonl")
    test_file = os.path.join(DATA_DIR, "test.jsonl")
    
    # 检查文件是否存在
    for file_path in [train_file, valid_file, test_file]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"找不到数据文件: {file_path}")
    
    # 加载数据集
    train_data = load_jsonl_data(train_file)
    valid_data = load_jsonl_data(valid_file)
    test_data = load_jsonl_data(test_file)
    
    print(f"成功加载数据:")
    print(f"  训练集: {len(train_data)} 条")
    print(f"  验证集: {len(valid_data)} 条") 
    print(f"  测试集: {len(test_data)} 条")
    
    # 合并所有数据训练tokenizer
    all_data = train_data + valid_data + test_data
    print(f"  总计: {len(all_data)} 条（用于训练tokenizer）")
    
    # 训练tokenizer
    tok_en, tok_zh = train_tokenizer(all_data)
    print("Tokenizer训练完成")
    
    # 处理并保存tokenized数据
    process_tokenized_data(train_data, valid_data, test_data, tok_en, tok_zh)
    
    return train_data, valid_data, test_data

def process_tokenized_data(train_data, valid_data, test_data, tok_en, tok_zh):
    """处理并保存tokenized数据"""
    print("处理并保存tokenized数据...")
    
    # 获取特殊标记ID
    cls_id_en = tok_en.token_to_id("[CLS]")
    sep_id_en = tok_en.token_to_id("[SEP]")
    cls_id_zh = tok_zh.token_to_id("[CLS]")
    sep_id_zh = tok_zh.token_to_id("[SEP]")

    def save_subset(subset, path, tok_src, tok_trg, cls_src, sep_src, cls_trg, sep_trg, is_chinese=False, subset_name=""):
        """保存子集数据"""
        if not subset:
            print(f"{subset_name}为空，跳过保存")
            return 0
            
        max_len = BASE_CONFIG['max_len'] - 2  # 减去[CLS]和[SEP]
        saved_count = 0
        
        with open(path, 'w', encoding='utf-8') as f:
            for item in subset:
                # 处理源语言（中文使用jieba分词）
                if is_chinese:
                    src_text = ' '.join(jieba.cut(item['zh']))
                else:
                    src_text = item['zh']
                
                # 处理目标语言
                trg_text = item['en']
                
                # 编码
                try:
                    src_ids = tok_src.encode(src_text).ids
                    trg_ids = tok_trg.encode(trg_text).ids
                except Exception as e:
                    print(f"编码错误: {e}")
                    continue
                
                # 截断过长的序列
                if len(src_ids) > max_len:
                    src_ids = src_ids[:max_len]
                if len(trg_ids) > max_len:
                    trg_ids = trg_ids[:max_len]
                
                out = {
                    "zh_ids": [cls_src] + src_ids + [sep_src],
                    "en_ids": [cls_trg] + trg_ids + [sep_trg]
                }
                f.write(json.dumps(out, ensure_ascii=False) + '\n')
                saved_count += 1
        
        print(f"{subset_name}: 已保存 {saved_count} 条到 {path}")
        return saved_count

    # 保存三个数据集
    train_count = save_subset(train_data, TRAIN_OUT, tok_zh, tok_en, 
                             cls_id_zh, sep_id_zh, cls_id_en, sep_id_en, 
                             is_chinese=True, subset_name="训练集")
    valid_count = save_subset(valid_data, VALID_OUT, tok_zh, tok_en,
                             cls_id_zh, sep_id_zh, cls_id_en, sep_id_en, 
                             is_chinese=True, subset_name="验证集")
    test_count = save_subset(test_data, TEST_OUT, tok_zh, tok_en,
                            cls_id_zh, sep_id_zh, cls_id_en, sep_id_en, 
                            is_chinese=True, subset_name="测试集")
    
    print(f"数据预处理完成: 训练集 {train_count} 条, 验证集 {valid_count} 条, 测试集 {test_count} 条")
    return train_count, valid_count, test_count

def run_training_ablation():
    """运行训练消融实验"""
    experiments = [
        ("baseline", {}),
        ("test", {'epochs': 1}),
        ("pos_relative", {'pos_mode': 'relative'}),
        ("norm_rms", {'norm_method': 'rms_norm'}),
        ("batch_32", {'batch_size': 32}),
        ("batch_128", {'batch_size': 128}),
        ("lr_e3", {'lr': 0.001}),
        ("lr_e5", {'lr': 0.00001}),
        ("model_min", {'d_model': 128, 'n_layers': 2, 'n_heads': 2}),
        ("model_small", {'d_model': 256, 'n_layers': 4, 'n_heads': 4}),
        ("model_large", {'d_model': 1024, 'n_layers': 8, 'n_heads': 8}),
    ]

    print(f"准备开始 {len(experiments)} 组训练实验...")
    
    for exp_name, override_params in experiments:
        current_config = BASE_CONFIG.copy()
        current_config.update(override_params)
        try:
            run_experiment(exp_name, current_config)
        except Exception as e:
            print(f"实验 {exp_name} 失败: {e}")
            continue

def run_evaluation_ablation():
    """运行评估消融实验"""
    experiments_config = [
        ("baseline", {}),
        ("test", {'epochs': 1}),
        ("pos_relative", {'pos_mode': 'relative'}),
        ("norm_rms", {'norm_method': 'rms_norm'}),
        ("batch_32", {'batch_size': 32}),
        ("batch_128", {'batch_size': 128}),
        ("lr_e-3", {'lr': 0.001}),
        ("lr_e-5", {'lr': 0.00001}),
        ("model_min", {'d_model': 128, 'n_layers': 2, 'n_heads': 2}),
        ("model_small", {'d_model': 256, 'n_layers': 4, 'n_heads': 4}),
        ("model_large", {'d_model': 1024, 'n_layers': 8, 'n_heads': 8}),
    ]

    evaluator = Evaluator()
    evaluator.run_ablation_study(experiments_config)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="机器翻译系统")
    parser.add_argument('--mode', choices=['preprocess', 'train', 'evaluate', 'full'], 
                       default='full', help='运行模式')
    parser.add_argument('--exp-name', help='特定实验名称（用于单独运行）')
    
    args = parser.parse_args()

    if args.mode == 'preprocess':
        preprocess_data()
        
    elif args.mode == 'train':
        if args.exp_name:
            # 运行单个实验
            if args.exp_name in EXPERIMENT_CONFIGS:
                config = BASE_CONFIG.copy()
                config.update(EXPERIMENT_CONFIGS[args.exp_name])
                print(f"运行单个实验: {args.exp_name}")
                run_experiment(args.exp_name, config)
            else:
                print(f"未知的实验名称: {args.exp_name}")
                print(f"可用的实验名称: {list(EXPERIMENT_CONFIGS.keys())}")
        else:
            # 运行所有消融实验
            run_training_ablation()
            
    elif args.mode == 'evaluate':
        if args.exp_name:
            # 评估单个实验
            if args.exp_name in EXPERIMENT_CONFIGS:
                config = BASE_CONFIG.copy()
                config.update(EXPERIMENT_CONFIGS[args.exp_name])
                evaluator = Evaluator()
                evaluator.evaluate_experiment(args.exp_name, config)
            else:
                print(f"未知的实验名称: {args.exp_name}")
        else:
            # 评估所有实验
            run_evaluation_ablation()
            
    elif args.mode == 'full':
        # 完整流程：预处理 → 训练 → 评估
        print("开始完整机器翻译流程...")
        
        # 1. 预处理
        train_data, valid_data, test_data = preprocess_data()
        print(f"数据统计: 训练集 {len(train_data)} 条, 验证集 {len(valid_data)} 条, 测试集 {len(test_data)} 条")
        
        # 2. 训练
        run_training_ablation()
        
        # 3. 评估
        run_evaluation_ablation()
        
        print("所有流程完成！")

    print("程序执行完毕")