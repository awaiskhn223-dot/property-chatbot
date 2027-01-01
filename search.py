import json
import pickle

import chromadb
import re

# -----------------------------
# File paths
# -----------------------------

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "properties"

BM25_PATH = "bm25_index.pkl"
PROPERTIES_PATH = "properties.jsonl"

# -----------------------------s
# Step 1: Load ChromaDB
# -----------------------------

def load_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(name=COLLECTION_NAME)

    return collection

# -----------------------------
# Step 2: Load BM25 index
# -----------------------------

def load_bm25_index():
    with open(BM25_PATH, "rb") as file:
        data = pickle.load(file)

    bm25 = data["bm25"]
    tokenized = data["tokenized"]

    result = {
        "bm25": bm25,
        "tokenized": tokenized,
    }

    return result

# -----------------------------
# Step 3: Load properties file
# -----------------------------

def load_properties():
    texts = []
    ids = []
    metadatas = []

    with open(PROPERTIES_PATH, "r", encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)

            text = row["text"]
            metadata = row["metadata"]
            property_id = metadata["property_id"]

            texts.append(text)
            ids.append(property_id)
            metadatas.append(metadata)

    result = {
        "texts": texts,
        "ids": ids,
        "metadatas": metadatas,
    }

    return result






##rrf code


def reciprocal_rank_fusion(ranked_lists, k=60):
    scores = {}

    for ranked_list in ranked_lists:
        rank = 1

        for property_id in ranked_list:
            if property_id not in scores:
                scores[property_id] = 0.0

            rrf_score = 1.0 / (k + rank)
            scores[property_id] = scores[property_id] + rrf_score

            rank = rank + 1

    fused = []

    for property_id in scores:
        score = scores[property_id]

        pair = (property_id, score)
        fused.append(pair)

    fused.sort(key=lambda x: x[1], reverse=True)

    return fused







from sentence_transformers import SentenceTransformer

def load_embedding_model():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return model







def vector_search_with_city_filter(collection, model, query, city, top_k=5):

    query_list = [query]
    embeddings = model.encode(query_list)
    query_embedding = embeddings.tolist()

    where = None

    if city is not None:
        where = {"city": city}

    vector_results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        where=where,
        include=["metadatas"],
    )

    vector_metadatas = vector_results["metadatas"][0]

    vector_ids = []

    for metadata in vector_metadatas:
        property_id = metadata["property_id"]
        vector_ids.append(property_id)

    return vector_ids






def bm25_search_with_city_filter(bm25, ids, metadatas, query, city, top_k=5):
    query_lower = query.lower()
    query_tokens = re.sub(r"[^\w\s]", " ", query_lower).split()

    scores = bm25.get_scores(query_tokens)

    scored = []

    for index in range(len(ids)):
        property_id = ids[index]
        score = float(scores[index])

        pair = (property_id, score)
        scored.append(pair)

    scored.sort(key=lambda x: x[1], reverse=True)

    bm25_ids = []

    for pair in scored:
        property_id = pair[0]

        index = ids.index(property_id)
        metadata = metadatas[index]

        if city is None:
            bm25_ids.append(property_id)

        if city is not None:
            if metadata["city"] == city:
                bm25_ids.append(property_id)

        if len(bm25_ids) == top_k:
            break

    return bm25_ids






def hybrid_search_with_city_filter(collection, model, bm25, ids, metadatas,
                                   query, city=None, top_k=5, rrf_k=60):
    vector_ids = vector_search_with_city_filter(
        collection, model, query, city=city, top_k=top_k
    )
    bm25_ids = bm25_search_with_city_filter(
        bm25, ids, metadatas, query, city=city, top_k=top_k
    )

    fused = reciprocal_rank_fusion([vector_ids, bm25_ids], k=rrf_k)
    return fused[:top_k]