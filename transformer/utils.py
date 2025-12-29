import torch
import torch.nn as nn
import time
import os
from tqdm import tqdm

class EarlyStopping:
    """早停机制"""
    def __init__(self, patience=15, min_delta=0.0, save_path='best_model.pt'):
        self.patience = patience
        self.min_delta = min_delta
        self.save_path = save_path
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model)
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        torch.save(model.state_dict(), self.save_path)

def manual_detokenize(text):
    """手动去标记化"""
    text = text.replace(" ##", "").replace("##", "")
    text = text.replace("ĠĠĠĠ", "")
    import re
    text = re.sub(r'\s+([.,!?;:])', r'\1', text)
    return text.strip()

def greedy_decode(model, src, src_mask, max_len, start_symbol, end_symbol, device):
    """贪婪解码"""
    src = src.to(device)
    src_mask = src_mask.to(device)
    memory = model.encode(src, src_mask)
    ys = torch.ones(1, 1).fill_(start_symbol).type(torch.long).to(device)
    
    for i in range(max_len - 1):
        from model import make_trg_mask
        tgt_mask = make_trg_mask(ys, 0)
        out = model.decode(ys, memory, src_mask, tgt_mask)
        prob = model.fc_out(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        next_word = next_word.item()

        ys = torch.cat([ys, torch.ones(1, 1).type_as(src.data).fill_(next_word)], dim=1)
        if next_word == end_symbol: break
    return ys