import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = "models/bert-base-multilingual-cased"

# full fine-tuning got OOM killed (8 GB ram). most of mbert is the 119k x 768
# word embedding matrix, adam keeps 2 extra copies of it. freezing just that
# matrix fixes it and with 100-400 examples we don't want to move it anyway

MAX_LEN = {"hi": 128, "ta": 64}  # bbc articles are long, tamil items are ~1-2 lines


def truncation_stats(tokenizer, texts, max_len):
    lens = np.array([len(tokenizer(t)["input_ids"]) for t in texts])
    return {"max_len": max_len, "mean_tokens": float(lens.mean()),
            "median_tokens": float(np.median(lens)), "share_truncated": float((lens > max_len).mean())}


class BertClassifier:
    def __init__(self, label_names, lang, lr=3e-5, batch_size=8, epochs=3):
        self.label_names = list(label_names)
        self.index = {l: i for i, l in enumerate(self.label_names)}
        self.lr, self.batch_size, self.max_len, self.epochs = lr, batch_size, MAX_LEN[lang], epochs
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, num_labels=len(self.label_names))
        self.model.bert.embeddings.word_embeddings.weight.requires_grad_(False)

    def _enc(self, texts):
        e = self.tokenizer(list(texts), truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt")
        return e["input_ids"], e["attention_mask"]

    def fit(self, texts, labels):
        ids, mask = self._enc(texts)
        y = torch.tensor([self.index[l] for l in labels])
        loader = DataLoader(TensorDataset(ids, mask, y), batch_size=self.batch_size, shuffle=True)
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=self.lr)
        self.model.train()
        for epoch in range(self.epochs):
            t = time.time()
            for i, m, yy in loader:
                loss = self.model(input_ids=i, attention_mask=m, labels=yy).loss
                loss.backward()
                opt.step()
                opt.zero_grad()
            print("epoch", epoch, "loss", loss.item(), time.time() - t)
        return self

    @torch.no_grad()
    def predict(self, texts):
        self.model.eval()
        ids, mask = self._enc(texts)
        preds = []
        for s in range(0, len(ids), 32):
            logits = self.model(input_ids=ids[s:s + 32], attention_mask=mask[s:s + 32]).logits
            preds += logits.argmax(-1).tolist()
        return [self.label_names[i] for i in preds]
