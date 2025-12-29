from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from config import *
import jieba

def train_tokenizer(data, vocab_size_en=30000, vocab_size_zh=30000):
    """训练分词器：中文使用jieba分词，英文使用BPE"""
    
    def train_english_bpe(sentences, filename):
        """训练英文BPE分词器"""
        tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
        tokenizer.decoder = decoders.Sequence([decoders.BPEDecoder(), decoders.Metaspace()])
        
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size_en, 
            special_tokens=SPECIAL_TOKENS, 
            min_frequency=2
        )
        tokenizer.train_from_iterator(sentences, trainer=trainer)
        tokenizer.save(filename)
        return tokenizer

    def train_chinese_wordlevel(sentences, filename):
        """训练中文词级别分词器（基于jieba分词）"""
        tokenizer = Tokenizer(models.WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        
        trainer = trainers.WordLevelTrainer(
            vocab_size=vocab_size_zh,
            special_tokens=SPECIAL_TOKENS,
            min_frequency=2
        )
        
        tokenizer.train_from_iterator(sentences, trainer=trainer)
        tokenizer.save(filename)
        return tokenizer

    # 准备数据
    chinese_sentences = []
    for item in data:
        segmented_text = ' '.join(jieba.cut(item['zh']))
        chinese_sentences.append(segmented_text)
    
    english_sentences = [item['en'] for item in data]

    # 训练分词器
    print("训练英文BPE分词器...")
    tok_en = train_english_bpe(english_sentences, TOKENIZER_EN)
    
    print("训练中文词级别分词器...")
    tok_zh = train_chinese_wordlevel(chinese_sentences, TOKENIZER_ZH)
    
    return tok_en, tok_zh

def load_tokenizers():
    """加载已训练的Tokenizer"""
    if not os.path.exists(TOKENIZER_ZH) or not os.path.exists(TOKENIZER_EN):
        raise FileNotFoundError("Tokenizer文件不存在，请先训练Tokenizer")
    
    tok_zh = Tokenizer.from_file(TOKENIZER_ZH)
    tok_en = Tokenizer.from_file(TOKENIZER_EN)
    
    # 获取特殊标记ID
    pad_id_zh = tok_zh.token_to_id("[PAD]") or 0
    pad_id_en = tok_en.token_to_id("[PAD]") or 0
    sos_id = tok_en.token_to_id("[CLS]") or 1
    eos_id = tok_en.token_to_id("[SEP]") or 2
    
    return {
        'tok_zh': tok_zh,
        'tok_en': tok_en,
        'src_pad_idx': pad_id_zh,
        'trg_pad_idx': pad_id_en,
        'sos_idx': sos_id,
        'eos_idx': eos_id,
        'src_vocab_size': tok_zh.get_vocab_size(),
        'trg_vocab_size': tok_en.get_vocab_size()
    }