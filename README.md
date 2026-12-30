# Claim-Verified Biomedical RAG

Enter a scientific claim. The app retrieves abstracts from SciFact, labels each one
SUPPORT, CONTRADICT or NEI (not enough information), writes a cited summary and
checks each sentence against the abstract it cites.

**Live demo:** https://huggingface.co/spaces/nashdacash/claim-verified-biomedical-rag

## Pipeline
1. BM25 + PubMedBERT (FAISS) retrieval, merged with Reciprocal Rank Fusion
2. BGE cross-encoder reranking
3. DeBERTa-v3 NLI stance check (pretrained, zero-shot)
4. Qwen2.5-1.5B-Instruct summary, with citations added by code
5. Sentence-level NLI faithfulness check

## Results (SciFact validation split)
| Retrieval: hybrid + reranker | Score |
|---|---|
| Recall@5 | 0.925 |
| MRR@5 | 0.835 |
| nDCG@10 | 0.866 |

Zero-shot stance check on 209 claim-abstract pairs: accuracy 0.71,
F1 0.81 (SUPPORT) and 0.72 (CONTRADICT).

A first DeBERTa fine-tuning attempt is in the notebook. It predicted SUPPORT for
every pair, so it is not used in the app.

## Files
- `app.py`: the deployed app
- `requirements.txt`: dependencies
- the notebook: data preparation, index building and evaluation

The app also needs `corpus.jsonl` (from the SciFact release), `index.faiss` and
`metadata.json` (both built by the notebook).

Research prototype, not medical advice.
