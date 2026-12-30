import spaces  # must be imported before torch on ZeroGPU
import json, re
from collections import Counter, defaultdict

import faiss
import gradio as gr
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

EMBED = "pritamdeka/S-PubMedBert-MS-MARCO"
RERANK = "BAAI/bge-reranker-base"
NLI = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
GEN = "Qwen/Qwen2.5-1.5B-Instruct"

# ---------- data ----------
docs = []
with open("corpus.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        abstract = r["abstract"]
        if isinstance(abstract, list):
            abstract = " ".join(s.strip() for s in abstract if s.strip())
        if abstract.strip():
            docs.append({"doc_id": str(r["doc_id"]), "title": r["title"], "abstract": abstract,
                         "text": (r["title"] + ". " + abstract).strip()})
by_id = {d["doc_id"]: d for d in docs}

index = faiss.read_index("index.faiss")
with open("metadata.json", encoding="utf-8") as f:
    assert json.load(f)["doc_ids"] == [d["doc_id"] for d in docs], "index.faiss does not match corpus.jsonl"

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

bm25 = BM25Okapi([tokenize(d["text"]) for d in docs])

# ---------- models ----------
embedder = SentenceTransformer(EMBED, device="cuda")
reranker = CrossEncoder(RERANK, device="cuda", max_length=512)
nli_tok = AutoTokenizer.from_pretrained(NLI)
nli_model = AutoModelForSequenceClassification.from_pretrained(NLI).to("cuda").eval()
gen_tok = AutoTokenizer.from_pretrained(GEN)
gen_model = AutoModelForCausalLM.from_pretrained(GEN, torch_dtype=torch.float16).to("cuda").eval()

# ---------- pipeline ----------
def retrieve(claim, candidates=20, final=8):
    scores = bm25.get_scores(tokenize(claim))
    sparse = [int(i) for i in np.argsort(scores)[::-1][:30]]
    qv = embedder.encode([claim], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    dense = [int(i) for i in index.search(qv, 30)[1][0] if i >= 0]
    fused = defaultdict(float)
    for ranking in (sparse, dense):
        for rank, i in enumerate(ranking, start=1):
            fused[i] += 1.0 / (60 + rank)
    top = sorted(fused, key=fused.get, reverse=True)[:candidates]
    rr = reranker.predict([(claim, docs[i]["text"]) for i in top], show_progress_bar=False)
    order = np.argsort(rr)[::-1][:final]
    return [{**docs[top[i]], "reranker_score": float(rr[i])} for i in order]

def stance(premise, hypothesis):
    x = nli_tok(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512).to("cuda")
    probs = torch.softmax(nli_model(**x).logits[0], dim=-1)
    i = int(probs.argmax())
    name = nli_model.config.id2label[i].lower()
    label = "SUPPORT" if "entail" in name else "CONTRADICT" if "contra" in name else "NEI"
    return label, float(probs[i])

def aggregate(evidence):
    c = Counter(e["stance"] for e in evidence)
    if c["SUPPORT"] and c["CONTRADICT"]:
        verdict = "MIXED_EVIDENCE"
    elif c["SUPPORT"]:
        verdict = "SUPPORTED_BY_RETRIEVED_EVIDENCE"
    elif c["CONTRADICT"]:
        verdict = "CONTRADICTED_BY_RETRIEVED_EVIDENCE"
    else:
        verdict = "INSUFFICIENT_EVIDENCE"
    return {"verdict": verdict, "conflict_flag": bool(c["SUPPORT"] and c["CONTRADICT"]),
            "counts": {k: c[k] for k in ("SUPPORT", "CONTRADICT", "NEI")}}

# THE ONLY PLACE TO CHANGE IF YOU LATER USE AN LLM API
def generate(prompt):
    messages = [
        {"role": "system", "content": "You are a careful biomedical evidence assistant. Use only the supplied evidence."},
        {"role": "user", "content": prompt},
    ]
    text = gen_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    x = gen_tok(text, return_tensors="pt").to("cuda")
    out = gen_model.generate(**x, max_new_tokens=120, do_sample=False,
                             repetition_penalty=1.05, pad_token_id=gen_tok.eos_token_id)
    return gen_tok.decode(out[0][x["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def audit(answer, evidence):
    used = {e["doc_id"] for e in evidence}
    rows = []
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", answer.strip()):
        ids = re.findall(r"\[(?:DocID:\s*)?(\d+)\]", sentence)
        clean = re.sub(r"\s*\[[^\]]*\]", "", sentence)
        if not ids:
            status = "REVIEW_NO_CITATION"
        elif any(i not in used for i in ids):
            status = "INVALID_CITATION"
        elif any(stance(by_id[i]["abstract"], clean)[0] == "SUPPORT" for i in ids):
            status = "SUPPORTED"
        else:
            status = "UNSUPPORTED_OR_UNCERTAIN"
        rows.append([sentence, ", ".join(ids), status])
    return rows

@spaces.GPU(duration=60)
def analyze(claim):
    if not claim or len(claim.strip()) < 8:
        raise gr.Error("Enter a claim with at least 8 characters.")
    evidence = retrieve(claim)
    for e in evidence:
        e["stance"], e["confidence"] = stance(e["abstract"], claim)
    summary = aggregate(evidence)
    relevant = sorted((e for e in evidence if e["stance"] != "NEI"),
                      key=lambda e: e["confidence"], reverse=True)[:3]
    sentences = []
    for e in relevant:
        text = generate(
            f"Claim: {claim}\n\nAbstract: {e['title']}\n{e['abstract'][:2000]}\n\n"
            "In ONE sentence, state the finding in this abstract that bears on the claim. "
            "Use only what the abstract says.")
        first = re.split(r"(?<=[.!?])\s+(?=[A-Z])", " ".join(text.split()))[0].rstrip(".!? ")
        sentences.append(f"{first} [{e['doc_id']}].")  # the code adds the citation, not the model
    if sentences:
        answer = " ".join(sentences)
        checks = audit(answer, evidence)
    else:
        answer = "The retrieved abstracts do not clearly support or contradict this claim."
        checks = []
    shown = [e for e in evidence if e["stance"] != "NEI"]
    table = [[e["doc_id"], e["title"], e["stance"], round(e["confidence"], 3)] for e in shown]
    title = {"SUPPORTED_BY_RETRIEVED_EVIDENCE": "✅ Supported",
             "CONTRADICTED_BY_RETRIEVED_EVIDENCE": "❌ Contradicted",
             "MIXED_EVIDENCE": "⚠️ Mixed evidence",
             "INSUFFICIENT_EVIDENCE": "❔ Not enough evidence"}[summary["verdict"]]
    view = (f"## {title}\n"
            f"**{summary['counts']['SUPPORT']}** supporting · **{summary['counts']['CONTRADICT']}** contradicting · "
            f"{len(evidence)} papers checked\n\n*Based only on the retrieved SciFact abstracts.*")
    return answer, view, table, checks

with gr.Blocks(title="Claim-Verified Biomedical RAG") as demo:
    gr.Markdown("# Claim-Verified Biomedical RAG\nResearch prototype over SciFact abstracts. Not medical advice.")
    claim = gr.Textbox(label="Scientific claim", lines=3)
    button = gr.Button("Analyze claim", variant="primary")
    summary = gr.Markdown()  # verdict first, then the explanation
    answer = gr.Markdown()
    table = gr.Dataframe(headers=["DocID", "Title", "Stance", "Confidence"], label="Evidence")
    checks = gr.Dataframe(headers=["Sentence", "Cited", "Status"], label="Faithfulness audit")
    button.click(analyze, claim, [answer, summary, table, checks])

demo.launch()
