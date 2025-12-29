import torch
import json
import os
from torch.utils.data import DataLoader
from config import *
from data_utils import TranslationDataset, get_collate_fn
from tokenizer_utils import load_tokenizer
from model import T5Translator

def evaluate_model():
    """评估T5翻译模型"""
    print("开始评估翻译模型...")
    
    # 检查模型文件是否存在
    model_path = os.path.join(CURRENT_DIR, 'models', 't5_translator.pt')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    # 检查测试数据是否存在
    if not os.path.exists(TEST_TOKENIZED):
        raise FileNotFoundError(f"测试数据文件不存在: {TEST_TOKENIZED}")
    
    # 加载tokenizer获取pad_idx
    tokenizer_info = load_tokenizer()
    pad_idx = tokenizer_info['pad_idx']
    
    # 初始化模型并加载权重
    model = T5Translator()
    model.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.model.eval()
    
    # 加载测试数据
    test_ds = TranslationDataset(TEST_TOKENIZED)
    test_dl = DataLoader(
        test_ds, 
        batch_size=32, 
        shuffle=False,
        collate_fn=get_collate_fn(pad_idx)
    )
    
    # 生成翻译
    predictions = []
    references = []
    
    print("正在进行翻译评估...")
    with torch.no_grad():
        for batch_idx, (src, trg) in enumerate(test_dl):
            # 确保数据在正确的设备上
            src = src.to(DEVICE)
            trg = trg.to(DEVICE)
            
            for i in range(src.size(0)):
                # 解码源文本（中文）
                src_text = model.tokenizer.decode(
                    src[i].tolist(), 
                    skip_special_tokens=True
                )
                
                # 生成翻译
                pred = model.generate(src_text)
                predictions.append(pred)
                
                # 获取参考译文（英文）
                ref_text = model.tokenizer.decode(
                    trg[i].tolist(), 
                    skip_special_tokens=True
                )
                references.append(ref_text)
            
            if (batch_idx + 1) % 10 == 0:
                print(f"已处理 {batch_idx + 1} 个批次")
    
    # 计算BLEU分数
    from sacrebleu import corpus_bleu
    bleu = corpus_bleu(predictions, [references]).score
    print(f"BLEU分数: {bleu:.2f}")
    
    # 保存评估结果
    results = {
        "bleu": bleu,
        "total_samples": len(predictions),
        "predictions": predictions[:10],
        "references": references[:10]
    }
    
    results_path = os.path.join(CURRENT_DIR, 'results', 'evaluation_results.json')
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"评估结果已保存至: {results_path}")
    
    print("\n翻译示例:")
    for i in range(min(5, len(predictions))):
        print(f"英文参考: {references[i]}")
        print(f"模型翻译: {predictions[i]}")
        print("-" * 80)
    
    return results