"""Fine-tuning multilingual BERT (bert-base-multilingual-cased) on CPU.

The 119k x 768 word-embedding matrix is frozen. With it trainable AdamW needs
~3 GB extra for that one tensor and the process got OOM-killed on an 8 GB
machine; freezing it is also a reasonable choice with 100-400 examples.
"""
import math
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

MODEL_DIR = "models/bert-base-multilingual-cased"
MAX_LEN = {"hi": 128, "ta": 64}  # BBC articles are long, iNLTK items are headlines/short blurbs


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def epochs_for(n_train):
    # fixed schedule, not tuned: small samples get more passes
    return 8 if n_train <= 150 else 3


def truncation_stats(tokenizer, texts, max_len):
    lens = [len(tokenizer(t, add_special_tokens=True)["input_ids"]) for t in texts]
    lens = np.array(lens)
    return {
        "max_len": max_len,
        "mean_tokens": float(lens.mean()),
        "median_tokens": float(np.median(lens)),
        "share_truncated": float((lens > max_len).mean()),
    }


class Encoded(torch.utils.data.Dataset):
    def __init__(self, enc, labels=None, langs=None):
        self.enc, self.labels, self.langs = enc, labels, langs

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[i])
        return item


def _encode(tokenizer, texts, max_len):
    return tokenizer(list(texts), truncation=True, max_length=max_len, padding="max_length")


class BertClassifier:
    """label_names: list of output classes. For joint training the names are
    prefixed with the language ('hi:india') and predict() masks out the other
    language's classes."""

    def __init__(self, label_names, lr=3e-5, batch_size=8, weight_decay=0.01, seed=0, model_dir=MODEL_DIR):
        self.label_names = list(label_names)
        self.index = {l: i for i, l in enumerate(self.label_names)}
        self.lr, self.batch_size, self.weight_decay, self.seed = lr, batch_size, weight_decay, seed
        self.model_dir = model_dir
        set_seed(seed)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=len(self.label_names))
        self.model.bert.embeddings.word_embeddings.weight.requires_grad_(False)

    def fit(self, texts, labels, langs):
        set_seed(self.seed)
        # encode per language so each gets its own max length
        enc = {"input_ids": [], "token_type_ids": [], "attention_mask": []}
        texts, labels, langs = list(texts), list(labels), list(langs)
        width = max(MAX_LEN[l] for l in set(langs))
        for t, lang in zip(texts, langs):
            e = self.tokenizer(t, truncation=True, max_length=MAX_LEN[lang], padding="max_length")
            for k in enc:
                enc[k].append(e[k] + [0] * (width - len(e[k])))
        y = [self.index[l] for l in labels]
        g = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(Encoded(enc, y), batch_size=self.batch_size, shuffle=True, generator=g)

        n_epochs = epochs_for(len(texts))
        steps = n_epochs * len(loader)
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        sched = get_linear_schedule_with_warmup(opt, math.ceil(0.1 * steps), steps)

        self.model.train()
        t0 = time.time()
        losses = []
        for _ in range(n_epochs):
            for batch in loader:
                out = self.model(**batch)
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                losses.append(out.loss.item())
        self.train_info = {
            "epochs": n_epochs,
            "steps": steps,
            "train_seconds": round(time.time() - t0, 1),
            "final_loss": float(np.mean(losses[-len(loader):])),
        }
        return self

    @torch.no_grad()
    def predict(self, texts, lang, allowed=None):
        """allowed: subset of label_names the prediction may come from"""
        self.model.eval()
        enc = _encode(self.tokenizer, texts, MAX_LEN[lang])
        loader = DataLoader(Encoded(enc), batch_size=32)
        mask = None
        if allowed is not None:
            mask = torch.full((len(self.label_names),), float("-inf"))
            mask[[self.index[a] for a in allowed]] = 0.0
        preds = []
        t0 = time.time()
        for batch in loader:
            logits = self.model(**batch).logits
            if mask is not None:
                logits = logits + mask
            preds += logits.argmax(-1).tolist()
        self.predict_seconds = round(time.time() - t0, 1)
        return [self.label_names[i] for i in preds]
