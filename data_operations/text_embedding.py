"""
Embed radiology reports with frozen Qwen3-Embedding-8B: masked-mean pool over the last hidden state,
L2-normalize, save as float16 next to each volume (<volume>.pt -> <volume>_text_embeddings.pt).

    from data_operations.text_embedding import text_embedding
    emb_paths = text_embedding(reports, pt_paths)
"""

import os

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "Qwen/Qwen3-Embedding-8B"
MAX_LENGTH = 8192


def text_embedding(reports, pt_paths):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to("cuda").eval()

    emb_paths = []
    for report, pt_path in zip(reports, pt_paths):
        inputs = tokenizer(report, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to("cuda")
        with torch.no_grad():
            hidden = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        emb = (hidden * mask).sum(1) / mask.sum(1)
        emb = F.normalize(emb, dim=-1)[0]

        emb_path = os.path.splitext(pt_path)[0] + "_text_embeddings.pt"
        torch.save({"text_embedding": emb.to(torch.float16).cpu()}, emb_path)
        emb_paths.append(emb_path)
    return emb_paths
