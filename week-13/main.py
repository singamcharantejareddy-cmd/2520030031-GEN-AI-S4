
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

DATA_DIR = Path(__file__).parent / "data"
MODEL = SentenceTransformer("all-MiniLM-L6-v2")

def load_documents():
    docs = []
    for file in DATA_DIR.glob("*.txt"):
        docs.append((file.name, file.read_text(encoding="utf-8")))
    return docs

def main():
    docs = load_documents()
    if not docs:
        print("Add course material .txt files to data folder")
        return

    names = [d[0] for d in docs]
    texts = [d[1] for d in docs]
    query = input("Enter course query: ")

    # Sentence Transformers
    doc_vectors = MODEL.encode(texts, normalize_embeddings=True)
    query_vector = MODEL.encode([query], normalize_embeddings=True)[0]
    embedding_scores = np.dot(doc_vectors, query_vector)

    # TF-IDF
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(texts)
    query_matrix = vectorizer.transform([query])
    tfidf_scores = cosine_similarity(query_matrix, matrix)[0]

    # BM25
    tokenized = [text.lower().split() for text in texts]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(query.lower().split())

    methods = [
        ("Sentence Transformers", embedding_scores),
        ("TF-IDF", tfidf_scores),
        ("BM25", bm25_scores)
    ]

    for method, scores in methods:
        print("\n", method)
        for i in np.argsort(scores)[::-1][:3]:
            print(names[i], "Score:", round(float(scores[i]), 4))

if __name__ == "__main__":
    main()
