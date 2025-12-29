from transformers import T5ForConditionalGeneration
from config import *
from tokenizer_utils import load_tokenizer

class T5Translator:
    def __init__(self):
        self.model = T5ForConditionalGeneration.from_pretrained(
            "./models/t5-large",
            local_files_only=True
        )
        self.tokenizer = load_tokenizer()['tokenizer']
        # 将模型移动到设备
        self.model.to(DEVICE)
    
    def generate(self, src_text, max_length=200):
        """生成翻译"""
        # 为T5添加翻译任务前缀
        input_text = f"translate Chinese to English: {src_text}"
        
        inputs = self.tokenizer(
            input_text, 
            return_tensors="pt", 
            padding="max_length", 
            truncation=True,
            max_length=BASE_CONFIG['max_len']
        )
        
        # 将输入数据移动到与模型相同的设备
        input_ids = inputs['input_ids'].to(DEVICE)
        attention_mask = inputs['attention_mask'].to(DEVICE)
        
        outputs = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            num_beams=4,
            early_stopping=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id
        )
        
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)