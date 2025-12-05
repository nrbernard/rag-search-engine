import json
import math
from pathlib import Path
import pickle
from collections import Counter
from typing import TypedDict
from cli.text_processor import TextProcessor
from cli.keyword_search_cli import BM25_B, BM25_K1


class Document(TypedDict):
    id: int
    title: str
    description: str


class SearchResult(TypedDict):
    id: int
    score: float
    title: str


class InvertedIndex:
    def __init__(self):
        self.text_processor = TextProcessor()
        self.index: dict[str, list[int]] = {}
        self.docmap: dict[int, Document] = {}
        self.term_frequencies: dict[int, Counter[str]] = {}
        self.doc_lengths: dict[int, int] = {}

    def __add_document(self, doc: Document):
        text = f"{doc['title']} {doc['description']}"
        tokens = self.text_processor.process(text)
        doc_id = doc["id"]
        self.docmap[doc_id] = doc
        self.doc_lengths[doc_id] = len(tokens)

        for token in tokens:
            if token not in self.index:
                self.index[token] = []

            if doc_id not in self.index[token]:
                self.index[token].append(doc_id)

            if doc_id not in self.term_frequencies:
                self.term_frequencies[doc_id] = Counter[str]()

            self.term_frequencies[doc_id][token] += 1

    def get_documents(self, term: str) -> list[int]:
        tokens = self.text_processor.process(term)
        if len(tokens) > 1:
            raise ValueError(f"Term '{term}' is not a single word")

        token = tokens[0]
        if token not in self.index:
            return []

        return sorted(self.index[token])

    def get_tf(self, doc_id: int, term: str) -> int:
        tokens = self.text_processor.process(term)

        if len(tokens) > 1:
            raise ValueError(f"Term '{term}' is not a single word")

        token = tokens[0]
        if doc_id not in self.term_frequencies:
            return 0

        doc_terms = self.term_frequencies[doc_id]
        if token not in doc_terms:
            return 0

        return doc_terms[token]

    def get_idf(self, term: str) -> float:
        tokens = self.text_processor.process(term)

        if len(tokens) > 1:
            raise ValueError(f"Term '{term}' is not a single word")

        token = tokens[0]
        doc_count = len(self.docmap)
        term_doc_count = len(self.index[token])
        return math.log((doc_count + 1) / (term_doc_count + 1))

    def get_tfidf(self, doc_id: int, term: str) -> float:
        tf = self.get_tf(doc_id, term)
        idf = self.get_idf(term)
        return tf * idf

    def get_bm25_idf(self, term: str) -> float:
        tokens = self.text_processor.process(term)
        if len(tokens) > 1:
            raise ValueError(f"Term '{term}' is not a single word")

        token = tokens[0]
        doc_count = len(self.docmap)
        term_doc_count = len(self.index[token])
        return math.log((doc_count - term_doc_count + 0.5) / (term_doc_count + 0.5) + 1)

    def get_bm25_tf(self, doc_id: int, term: str, k1=BM25_K1, b=BM25_B) -> float:
        tokens = self.text_processor.process(term)
        if len(tokens) > 1:
            raise ValueError(f"Term '{term}' is not a single word")

        tf = float(self.get_tf(doc_id, term))
        doc_length = self.doc_lengths[doc_id]
        avg_doc_length = self.__get_average_doc_length()
        length_norm = 1 - b + b * (doc_length / avg_doc_length)
        return (tf * (k1 + 1)) / (tf + k1 * length_norm)

    def bm25(self, doc_id: int, term: str) -> float:
        bm25_tf = self.get_bm25_tf(doc_id, term)
        bm25_idf = self.get_bm25_idf(term)

        return bm25_tf * bm25_idf

    def bm25_search(self, query: str, limit: int = 5) -> list[SearchResult]:
        tokens = self.text_processor.process(query)
        scores: dict[int, float] = {}

        for doc_id in self.docmap:
            total_score = 0.0
            for token in tokens:
                bm25_score = self.bm25(doc_id, token)
                total_score += bm25_score

            scores[doc_id] = total_score

        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        results: list[SearchResult] = []

        for doc in sorted_docs:
            if len(results) >= limit:
                return results

            doc_id = doc[0]
            results.append(
                {"id": doc_id, "score": doc[1], "title": self.docmap[doc_id]["title"]}
            )

        return results

    def build(self, data: list[Document] | None = None) -> None:
        if data is None:
            movies = json.load(open("data/movies.json"))["movies"]
        else:
            movies = data

        for movie in movies:
            self.__add_document(movie)

    def save(self):
        cache_dir = Path("cache")
        if not cache_dir.exists():
            cache_dir.mkdir(parents=True, exist_ok=True)

        with open(cache_dir / "index.pkl", "wb") as f:
            pickle.dump(self.index, f)

        with open(cache_dir / "docmap.pkl", "wb") as f:
            pickle.dump(self.docmap, f)

        with open(cache_dir / "term_frequencies.pkl", "wb") as f:
            pickle.dump(self.term_frequencies, f)

        with open(cache_dir / "doc_lengths.pkl", "wb") as f:
            pickle.dump(self.doc_lengths, f)

    def load(self):
        cache_dir = Path("cache")

        if not cache_dir.exists():
            raise FileNotFoundError(f"Cache directory '{cache_dir}' does not exist")

        index_file = cache_dir / "index.pkl"
        docmap_file = cache_dir / "docmap.pkl"
        term_frequencies_file = cache_dir / "term_frequencies.pkl"
        doc_lengths_file = cache_dir / "doc_lengths.pkl"

        if not index_file.exists():
            raise FileNotFoundError(f"Index file '{index_file}' does not exist")

        if not docmap_file.exists():
            raise FileNotFoundError(f"Docmap file '{docmap_file}' does not exist")

        if not term_frequencies_file.exists():
            raise FileNotFoundError(
                f"Docmap file '{term_frequencies_file}' does not exist"
            )

        if not doc_lengths_file.exists():
            raise FileNotFoundError(f"Docmap file '{doc_lengths_file}' does not exist")

        with open(index_file, "rb") as f:
            self.index = pickle.load(f)

        with open(docmap_file, "rb") as f:
            self.docmap = pickle.load(f)

        with open(term_frequencies_file, "rb") as f:
            self.term_frequencies = pickle.load(f)

        with open(doc_lengths_file, "rb") as f:
            self.doc_lengths = pickle.load(f)

    def __get_average_doc_length(self) -> float:
        doc_count = len(self.doc_lengths)
        if doc_count == 0:
            return 0.0

        return sum(self.doc_lengths.values()) / doc_count
