import os
import json
import time
import numpy as np
from collections import defaultdict

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

# ================= CONFIG ================= #

DATA_DIR = "final_text"
VECTOR_BASE_DIR = "faiss_indexes"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 80
TOP_K = 5

# ================= LOAD DOCUMENTS ================= #

def load_documents_by_component(component):
    docs = []
    comp_dir = os.path.join(DATA_DIR, component)

    for fname in os.listdir(comp_dir):
        if not fname.endswith(".txt"):
            continue

        path = os.path.join(comp_dir, fname)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()

        if not text:
            continue

        docs.append(
            Document(
                page_content=text,
                metadata={
                    "component": component,
                    "source": fname
                }
            )
        )

    return docs

# ================= BUILD INDEX PER COMPONENT ================= #

def build_indexes():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"batch_size": 32}
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    for component in os.listdir(DATA_DIR):
        comp_dir = os.path.join(DATA_DIR, component)
        if not os.path.isdir(comp_dir):
            continue

        print(f"\n🔧 Building index for component: {component}")

        out_dir = os.path.join(VECTOR_BASE_DIR, component)
        if os.path.exists(out_dir):
            print("   ✔ Index already exists, skipping")
            continue

        os.makedirs(out_dir, exist_ok=True)

        docs = load_documents_by_component(component)
        chunks = splitter.split_documents(docs)

        print(f"   • Files  : {len(docs)}")
        print(f"   • Chunks : {len(chunks)}")

        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(out_dir)

        print(f"   ✅ Saved FAISS index → {out_dir}")

# ================= METRIC EVALUATION ================= #

def evaluate():
    with open("eval_questions.json", "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    hits = defaultdict(int)
    reciprocal_ranks = []
    latencies = []

    for item in eval_data:
        question = item["question"]
        component = item["expected_component"]

        index_dir = os.path.join(VECTOR_BASE_DIR, component)
        if not os.path.exists(index_dir):
            continue

        vectorstore = FAISS.load_local(
            index_dir,
            embeddings,
            allow_dangerous_deserialization=True
        )

        start = time.time()
        results = vectorstore.similarity_search(question, k=TOP_K)
        latencies.append(time.time() - start)

        found_rank = None
        for rank, doc in enumerate(results, start=1):
            if doc.metadata.get("component") == component:
                found_rank = rank
                break

        for k in [1, 3, 5]:
            if found_rank and found_rank <= k:
                hits[k] += 1

        reciprocal_ranks.append(
            1 / found_rank if found_rank else 0
        )

    n = len(eval_data)

    print("\n📊 RAG METRICS")
    print("-" * 40)
    print(f"Total queries : {n}")
    print(f"Hit@1 : {hits[1] / n:.2f}")
    print(f"Hit@3 : {hits[3] / n:.2f}")
    print(f"Hit@5 : {hits[5] / n:.2f}")
    print(f"MRR   : {np.mean(reciprocal_ranks):.3f}")
    print(f"Avg latency : {np.mean(latencies)*1000:.1f} ms")
    print("-" * 40)

# ================= MAIN ================= #

def main():
    if not os.path.exists(VECTOR_BASE_DIR):
        os.makedirs(VECTOR_BASE_DIR, exist_ok=True)

    build_indexes()
    evaluate()

if __name__ == "__main__":
    main()
