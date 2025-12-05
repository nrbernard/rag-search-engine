from heapq import nlargest
import json
from pathlib import Path
from typing import TypedDict
from sentence_transformers import SentenceTransformer
import numpy as np


class Document(TypedDict):
    id: int
    title: str
    description: str


class SemanticSearch:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.embeddings = None
        self.documents: list[Document] = None
        self.document_map: dict[int, Document] = {}

    def generate_embedding(self, text: str):
        clean_text = text.strip()

        if len(clean_text) == 0:
            raise ValueError("The input text is blank")

        embeddings = self.model.encode([clean_text])

        return embeddings[0]

    def build_embeddings(self, documents: list[Document]):
        self.documents = documents

        movies = []
        for doc in documents:
            self.document_map[doc["id"]] = doc
            movies.append(f"{doc['title']}: {doc['description']}")

        embeddings = self.model.encode(movies, show_progress_bar=True)
        self.embeddings = embeddings

        np.save("cache/movie_embeddings.npy", embeddings)

        return self.embeddings

    def load_or_create_embeddings(self, documents):
        self.documents = documents

        for doc in documents:
            self.document_map[doc["id"]] = doc

        cache_dir = Path("cache")
        embeddings_file = cache_dir / "movie_embeddings.npy"

        if embeddings_file.exists():
            self.embeddings = np.load(embeddings_file)

            if len(self.embeddings) == len(documents):
                return self.embeddings
        else:
            return self.build_embeddings(documents)

    def search(self, query, limit):
        if self.embeddings is None or self.embeddings.size == 0:
            raise ValueError(
                "No embeddings loaded. Call `load_or_create_embeddings` first."
            )

        query_embedding = self.generate_embedding(query)
        scores = (
            (cosine_similarity(query_embedding, doc_embedding), doc)
            for doc_embedding, doc in zip(self.embeddings, self.documents)
        )

        top_docs = nlargest(limit, scores, key=lambda x: x[0])
        return [
            {"score": score, "title": doc["title"], "description": doc["description"]}
            for score, doc in top_docs
        ]


def verify_model():
    search = SemanticSearch()

    print(f"Model loaded: {search.model}")
    print(f"Max sequence length: {search.model.max_seq_length}")


def embed_text(text: str):
    search = SemanticSearch()

    embedding = search.generate_embedding(text)

    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")


def verify_embeddings():
    documents = json.load(open("data/movies.json"))["movies"]

    search = SemanticSearch()
    embeddings = search.load_or_create_embeddings(documents)

    print(f"Number of docs:   {len(documents)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )


def embed_query_text(query: str):
    search = SemanticSearch()

    embedding = search.generate_embedding(query)

    print(f"Query: {query}")
    print(f"Shape: {embedding.shape}")
    print(f"First 5 dimensions: {embedding[:5]}")


def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)
