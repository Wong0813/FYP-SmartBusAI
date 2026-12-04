"""
SmartBus UPSI — Build Knowledge Base Embeddings
Encodes upsi_knowledge_base.json queries using sentence-transformers (paraphrase-multilingual-MiniLM-L12-v2)
Outputs:
  - models/kb_embeddings.npy
  - models/kb_index_map.json
"""

import os
import sys
import json
import numpy as np

# Reconfigure stdout for utf-8 on Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

MODEL_NAME = 'paraphrase-multilingual-MiniLM-L12-v2'

def build_embeddings():
    cur = os.path.abspath(__file__)
    while os.path.basename(cur) != 'smartbus-ai' and os.path.dirname(cur) != cur:
        cur = os.path.dirname(cur)
    base_dir = cur if os.path.basename(cur) == 'smartbus-ai' else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    kb_path = os.path.join(base_dir, 'data', 'chatbot', 'upsi_knowledge_base.json')
    models_dir = os.path.join(base_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    emb_output_path = os.path.join(models_dir, 'kb_embeddings.npy')
    map_output_path = os.path.join(models_dir, 'kb_index_map.json')

    print(f"[*] Loading knowledge base from: {kb_path}")
    with open(kb_path, 'r', encoding='utf-8') as f:
        kb = json.load(f)

    corpus_texts = []
    index_map = []  # [{ "kb_idx": i, "id": item_id, "text": phrase }]

    for kb_idx, item in enumerate(kb):
        item_id = item.get('id', str(kb_idx))
        queries = item.get('queries', [])
        keywords = item.get('keywords', [])

        # Combine queries & keywords
        phrases = []
        for q in queries:
            q_clean = q.strip()
            if q_clean and q_clean not in phrases:
                phrases.append(q_clean)
        for kw in keywords:
            kw_clean = kw.strip()
            if kw_clean and kw_clean not in phrases:
                phrases.append(kw_clean)

        for text in phrases:
            corpus_texts.append(text)
            index_map.append({
                "kb_idx": kb_idx,
                "id": item_id,
                "text": text
            })

    print(f"[*] Total phrases collected: {len(corpus_texts)} across {len(kb)} KB entries")

    print(f"[*] Loading SentenceTransformer model: {MODEL_NAME} ...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL_NAME)

    print(f"[*] Encoding {len(corpus_texts)} phrases into dense vectors (normalize_embeddings=True)...")
    embeddings = model.encode(corpus_texts, normalize_embeddings=True, show_progress_bar=True)
    embeddings = np.array(embeddings, dtype=np.float32)

    print(f"[*] Embeddings shape: {embeddings.shape}")
    np.save(emb_output_path, embeddings)
    print(f"[✓] Saved embeddings to: {emb_output_path}")

    with open(map_output_path, 'w', encoding='utf-8') as f:
        json.dump(index_map, f, ensure_ascii=False, indent=2)
    print(f"[✓] Saved index map to: {map_output_path}")

    print("\n[SUCCESS] Knowledge base embeddings built successfully!")

if __name__ == '__main__':
    build_embeddings()
