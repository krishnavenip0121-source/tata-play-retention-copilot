import glob
import os
import re

import chromadb
import numpy as np
import pandas as pd
from chromadb.utils import embedding_functions

import mock_llm
from llm_client import call_llm, reset_stats

os.makedirs("outputs", exist_ok=True)


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks where every chunk adds new characters."""
    chunks = []
    step = size - overlap
    start = 0
    while start == 0 or (start + overlap < len(text)):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def build_policy_collection(collection_name, size=400, overlap=60):
    """Create an in-memory ChromaDB cosine collection of chunked policy files."""
    client = chromadb.Client()
    # Delete if already exists in the same Python session
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(name=collection_name)

    embed_fn = embedding_functions.ONNXMiniLM_L6_V2()
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=embed_fn,
    )

    ids = []
    documents = []
    metadatas = []
    per_file_counts = {}

    for path in sorted(glob.glob(os.path.join("data", "policies", "*.txt"))):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            content = f.read().strip()

        pieces = chunk_text(content, size=size, overlap=overlap)
        per_file_counts[fname] = len(pieces)
        for idx, piece in enumerate(pieces):
            ids.append(f"{fname}::chunk_{idx}")
            documents.append(piece)
            metadatas.append({"source": fname, "chunk": idx})

    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return collection, per_file_counts


def retrieve(collection, query, k=3):
    """Retrieve top-k policy chunks with cosine similarity (1 - cosine distance)."""
    res = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append(
            {
                "source": meta["source"],
                "chunk": meta["chunk"],
                "similarity": float(1.0 - dist),
                "text": doc,
            }
        )
    return hits


def keyword_baseline_predict(question, policy_texts):
    """Pick the policy file sharing the most non-stopword tokens with the question."""
    q_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best_file = None
    best_overlap = -1
    for fname in sorted(policy_texts.keys()):  # alphabetical tie-break
        p_words = set(re.findall(r"[a-z]+", policy_texts[fname].lower())) - mock_llm.STOP
        overlap = len(q_words & p_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_file = fname
    return best_file


if __name__ == "__main__":
    print("==========================================")
    print("PART D - TASK 4(a) & 4(b): CHUNK & INDEX (400/60)")
    print("==========================================")

    col_400, counts_400 = build_policy_collection("policies_400_60", size=400, overlap=60)
    print(f"Total chunks (size=400, overlap=60): {sum(counts_400.values())}")
    for fname, cnt in sorted(counts_400.items()):
        print(f"  {fname:32s}: {cnt} chunks")

    print("\n==========================================")
    print("PART D - TASK 4(c): RETRIEVAL & KEYWORD BASELINE")
    print("==========================================")

    eval_df = pd.read_csv("data/raw/policy_eval.csv").fillna("")
    policy_texts = {}
    for path in sorted(glob.glob(os.path.join("data", "policies", "*.txt"))):
        with open(path, "r", encoding="utf-8") as f:
            policy_texts[os.path.basename(path)] = f.read()

    ans_top1_sims = []
    unans_top1_sims = []
    top3_hits = 0
    top1_hits = 0
    kw_top1_hits = 0

    retrieval_cache = []
    for row in eval_df.itertuples():
        hits = retrieve(col_400, row.question, k=3)
        retrieval_cache.append(hits)
        top1_src = hits[0]["source"]
        top1_sim = hits[0]["similarity"]
        top3_srcs = [h["source"] for h in hits]

        if row.expected_file != "":
            ans_top1_sims.append(top1_sim)
            if row.expected_file in top3_srcs:
                top3_hits += 1
            if row.expected_file == top1_src:
                top1_hits += 1
            kw_pred = keyword_baseline_predict(row.question, policy_texts)
            if kw_pred == row.expected_file:
                kw_top1_hits += 1
        else:
            unans_top1_sims.append((row.question, top1_src, top1_sim))

    print(f"Answerable (12) -> Top-3 file hits: {top3_hits}/12 | Top-1 file hits: {top1_hits}/12")
    print(
        f"Answerable Top-1 similarity range: {min(ans_top1_sims):.3f} to {max(ans_top1_sims):.3f} "
        f"(mean {np.mean(ans_top1_sims):.3f})"
    )
    print("Unanswerable (4) Top-1 similarities:")
    for q, src, sim in unans_top1_sims:
        print(f"  {sim:+.3f} ({src}) -> {q}")
    print(f"Keyword Baseline Top-1 accuracy (12 answerable): {kw_top1_hits}/12")

    print("\n==========================================")
    print("PART D - TASK 4(d): CALIBRATE & GROUNDED QA")
    print("==========================================")

    min_ans = min(ans_top1_sims)
    max_unans = max(x[2] for x in unans_top1_sims)
    threshold = round((min_ans + max_unans) / 2, 3)
    margin = min_ans - max_unans
    print(f"Calibrated rejection threshold: {threshold:.3f} (margin between ranges: {margin:.3f})")

    FALLBACK = "I don't have enough information to answer that."
    GROUNDED_SYS = (
        "POLICY ASSISTANT. Answer the user's question using only the context below. "
        "If the context does not contain the answer, respond with: "
        "I don't have enough information to answer that."
    )
    UNGROUNDED_SYS = "POLICY ASSISTANT. Answer the question."

    def answer_question(collection, question, thresh):
        hits = retrieve(collection, question, k=3)
        if hits[0]["similarity"] < thresh:
            return FALLBACK, []
        ctx_blocks = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        user_msg = f"CONTEXT:\n{ctx_blocks}\n\nQUESTION:\n{question}"
        reply = call_llm(
            [
                {"role": "system", "content": GROUNDED_SYS},
                {"role": "user", "content": user_msg},
            ]
        )
        return reply, [h["source"] for h in hits]

    mock_llm.reset()
    reset_stats()

    rag_rows = []
    grounded_fact_hits = 0
    unans_fallback_hits = 0

    for row in eval_df.itertuples():
        hits = retrieve(col_400, row.question, k=3)
        top1_src = hits[0]["source"]
        top1_sim = round(hits[0]["similarity"], 4)
        hit_at_3 = int(row.expected_file in [h["source"] for h in hits]) if row.expected_file else 0

        g_ans, _ = answer_question(col_400, row.question, threshold)

        ctx_blocks = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        ug_ans = call_llm(
            [
                {"role": "system", "content": UNGROUNDED_SYS},
                {"role": "user", "content": f"CONTEXT:\n{ctx_blocks}\n\nQUESTION:\n{row.question}"},
            ]
        )

        if row.expected_file != "":
            # Normalize whitespace/newlines when checking expected_fact across chunk boundaries
            norm_ans = " ".join(g_ans.split())
            if row.expected_fact in norm_ans:
                grounded_fact_hits += 1
        else:
            if g_ans.strip() == FALLBACK:
                unans_fallback_hits += 1

        rag_rows.append(
            {
                "question": row.question,
                "expected_file": row.expected_file,
                "top1_source": top1_src,
                "top1_similarity": top1_sim,
                "hit_at_3": hit_at_3,
                "grounded_answer": g_ans,
                "ungrounded_answer": ug_ans,
            }
        )

    rag_eval_df = pd.DataFrame(rag_rows)
    rag_eval_df.to_csv("outputs/rag_eval.csv", index=False)
    print(f"Grounded answers containing expected fact (12 answerable): {grounded_fact_hits}/12")
    print(f"Unanswerable questions receiving exact fallback (4): {unans_fallback_hits}/4")
    print(f"Unique ungrounded answers across all 16 questions: {rag_eval_df['ungrounded_answer'].nunique()}")
    print("Saved: outputs/rag_eval.csv (16 rows)")

    print("\n==========================================")
    print("PART D - TASK 4(e): SMALLER CHUNKS (200/30)")
    print("==========================================")

    col_200, counts_200 = build_policy_collection("policies_200_30", size=200, overlap=30)
    print(f"Total chunks (size=200, overlap=30): {sum(counts_200.values())}")

    mock_llm.reset()
    reset_stats()

    small_top3_fact_hits = 0
    small_grounded_fact_hits = 0

    for row in eval_df[eval_df["expected_file"] != ""].itertuples():
        hits_200 = retrieve(col_200, row.question, k=3)
        combined_top3 = " ".join(" ".join(h["text"].split()) for h in hits_200)
        if row.expected_fact in combined_top3:
            small_top3_fact_hits += 1

        g_ans_200, _ = answer_question(col_200, row.question, threshold)
        if row.expected_fact in " ".join(g_ans_200.split()):
            small_grounded_fact_hits += 1

    print(f"Answerable (12) -> Expected fact in top-3 chunks: {small_top3_fact_hits}/12")
    print(f"Answerable (12) -> Grounded answer contains fact: {small_grounded_fact_hits}/12")
