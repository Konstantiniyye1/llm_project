import torch
import json
import os
import pandas as pd
from tqdm import tqdm
import sacrebleu
import jieba

from config import *
from data_utils import TranslationDataset
from tokenizer_utils import load_tokenizers
from model import make_model
from utils import greedy_decode, beam_search_decode, manual_detokenize

class LSTMEvaluator:
    """LSTM模型评估器"""
    def __init__(self):
        self.tokenizer_info = load_tokenizers()
        self.device = torch.device(DEVICE)
        
        # 加载测试数据
        self.test_samples = []
        if os.path.exists(TEST_OUT):
            with open(TEST_OUT, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        self.test_samples.append(json.loads(line))
            print(f"加载了 {len(self.test_samples)} 个测试样本")
        else:
            print(f"测试文件不存在: {TEST_OUT}")

    def decode_chinese_jieba(self, token_ids):
        """解码中文文本（使用jieba分词）"""
        text = self.tokenizer_info['tok_zh'].decode(token_ids)
        text = manual_detokenize(text)
        return text

    def evaluate_experiment(self, exp_name, config, num_examples=5, decoding_strategy='greedy'):
        """评估单个实验"""
        print(f"评估实验: {exp_name}")
        
        try:
            model = make_model(
                src_vocab_size=self.tokenizer_info['src_vocab_size'],
                trg_vocab_size=self.tokenizer_info['trg_vocab_size'],
                src_pad_idx=self.tokenizer_info['src_pad_idx'],
                trg_pad_idx=self.tokenizer_info['trg_pad_idx'],
                config=config,
                device=self.device
            )
        except Exception as e:
            print(f"模型初始化失败: {e}")
            return None

        # 加载模型权重
        ckpt_path = os.path.join(CURRENT_DIR, "checkpoints", exp_name, "best_model.pt")
        if os.path.exists(ckpt_path):
            try:
                model.load_state_dict(torch.load(ckpt_path, map_location=self.device))
                model.eval()
                print(f"成功加载模型权重: {ckpt_path}")
            except Exception as e:
                print(f"权重加载失败: {e}")
                return None
        else:
            print(f"检查点不存在: {ckpt_path}")
            return None

        # 推理
        preds, refs = [], []
        examples = []
        
        for i, item in enumerate(tqdm(self.test_samples, desc=f"推理 {exp_name}", leave=False)):
            zh_ids = item['zh_ids']
            en_ids = item['en_ids']
            
            # 解码中文原文
            src_text = self.decode_chinese_jieba(zh_ids)
            
            # 解码参考译文
            ref_text = self.tokenizer_info['tok_en'].decode(en_ids)
            ref_text = manual_detokenize(ref_text)
            
            # 模型推理
            src_tensor = torch.tensor(zh_ids).unsqueeze(0).to(self.device)
            
            if decoding_strategy == 'greedy':
                out_tokens = greedy_decode(
                    model, src_tensor, None, max_len=100,
                    start_symbol=self.tokenizer_info['sos_idx'],
                    end_symbol=self.tokenizer_info['eos_idx'],
                    device=self.device
                )
            elif decoding_strategy == 'beam':
                out_tokens = beam_search_decode(
                    model, src_tensor, None, max_len=100,
                    start_symbol=self.tokenizer_info['sos_idx'],
                    end_symbol=self.tokenizer_info['eos_idx'],
                    device=self.device,
                    beam_size=config.get('beam_size', 5)
                )
            else:
                raise ValueError("解码策略必须是 'greedy' 或 'beam'")
            
            out_ids = out_tokens.squeeze().tolist()
            if isinstance(out_ids, int):
                out_ids = [out_ids]
            
            # 过滤特殊标记
            filtered_ids = []
            for idx in out_ids:
                if idx == self.tokenizer_info['sos_idx']:
                    continue
                if idx == self.tokenizer_info['eos_idx']:
                    break
                filtered_ids.append(idx)
            
            # 解码模型预测
            pred_text = self.tokenizer_info['tok_en'].decode(filtered_ids)
            pred_text = manual_detokenize(pred_text)
            
            preds.append(pred_text)
            refs.append(ref_text)
            
            # 保存前几个示例用于展示
            if i < num_examples:
                examples.append({
                    "原文": src_text,
                    "参考译文": ref_text,
                    "模型译文": pred_text,
                    "解码策略": decoding_strategy
                })

        # 计算BLEU分数
        score = 0.0
        if sacrebleu and refs:
            score = sacrebleu.corpus_bleu(preds, [refs], tokenize='13a').score
        
        print(f"BLEU分数: {score:.2f}")
        print(f"解码策略: {decoding_strategy}")
        
        # 打印翻译示例
        print(f"翻译示例 (前 {min(num_examples, len(examples))} 个):")
        print("=" * 80)
        for i, example in enumerate(examples, 1):
            print(f"示例 {i}:")
            print(f"  中文原文: {example['原文']}")
            print(f"  参考译文: {example['参考译文']}")
            print(f"  模型译文: {example['模型译文']}")
            print(f"  解码策略: {example['解码策略']}")
            print("-" * 80)
        
        return {
            "Experiment": exp_name,
            "BLEU": round(score, 2),
            "Decoding_Strategy": decoding_strategy,
            "Config": str(config),
            "Sample_Prediction": preds[0] if preds else "",
            "Examples": examples
        }

    def compare_decoding_strategies(self, exp_name, config, num_examples=3):
        """比较不同解码策略"""
        print(f"比较解码策略: {exp_name}")
        
        results = []
        
        # 贪婪解码
        greedy_result = self.evaluate_experiment(
            exp_name, config, num_examples, 'greedy'
        )
        if greedy_result:
            results.append(greedy_result)
        
        # 束搜索解码
        beam_result = self.evaluate_experiment(
            exp_name, config, num_examples, 'beam'
        )
        if beam_result:
            results.append(beam_result)
        
        # 输出比较结果
        if results:
            print("\n" + "="*80)
            print("解码策略比较结果")
            for res in results:
                print(f"策略: {res['Decoding_Strategy']} | BLEU: {res['BLEU']:.2f}")
        
        return results

    def compare_attention_types(self, experiments_list, num_examples=3):
        """比较不同注意力机制"""
        results = []
        print(f"开始注意力机制比较评估 (共 {len(experiments_list)} 组)...")
        
        for exp_name, config in experiments_list:
            res = self.evaluate_experiment(exp_name, config, num_examples)
            if res:
                results.append(res)
        
        # 输出结果
        if results:
            print("\n" + "="*80)
            print("注意力机制比较报告")
            
            df = pd.DataFrame([{
                "Experiment": r["Experiment"],
                "Attention_Type": eval(r["Config"])['attention_type'],
                "BLEU": r["BLEU"]
            } for r in results])
            
            print(df.to_markdown(index=False))
            
            # 保存结果
            results_path = os.path.join(CURRENT_DIR, "attention_comparison_results.csv")
            df.to_csv(results_path, index=False)
            print(f"结果已保存至: {results_path}")
        
        return results

    def run_ablation_study(self, experiments_list, num_examples=3):
        """运行消融实验"""
        results = []
        print(f"开始消融实验评估 (共 {len(experiments_list)} 组)...")
        
        for exp_name, config in experiments_list:
            res = self.evaluate_experiment(exp_name, config, num_examples)
            if res:
                results.append(res)
        
        # 输出结果
        print("\n" + "="*80)
        print("LSTM消融实验最终报告")
        
        if results:
            # 创建简化结果用于表格显示
            simple_results = []
            for res in results:
                simple_res = {
                    "Experiment": res["Experiment"],
                    "BLEU": res["BLEU"],
                    "Sample_Prediction": res["Sample_Prediction"]
                }
                simple_results.append(simple_res)
            
            df = pd.DataFrame(simple_results)
            cols = ["Experiment", "BLEU", "Sample_Prediction"]
            print(df[cols].to_markdown(index=False))
            
            # 保存详细结果到JSON文件
            detailed_results_path = os.path.join(CURRENT_DIR, "detailed_lstm_ablation_results.json")
            with open(detailed_results_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"详细结果已保存至: {detailed_results_path}")
            
            # 保存简化结果到CSV
            results_path = os.path.join(CURRENT_DIR, "lstm_ablation_results.csv")
            df.to_csv(results_path, index=False)
            print(f"简化结果已保存至: {results_path}")
        else:
            print("未产生有效结果")
        
        return results