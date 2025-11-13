import json
from pathlib import Path
import pickle
from cli.text_processor import TextProcessor


class InvertedIndex:
    def __init__(self):
        self.index = {}
        self.docmap = {}

    def _add_document(self, doc_id, text):
       processor = TextProcessor()
       
       result = processor.process(text)

       for token in result:
           if token not in self.index:
               self.index[token] = []
           self.index[token].append(doc_id)
           self.docmap[doc_id] = text

    def get_documents(self, term):
        token = term.lower()
        if token not in self.index:
            return []

        return sorted(self.index[token])

    def build(self):
        movies = json.load(open("data/movies.json"))["movies"]
        for movie in movies:
            self._add_document(movie['id'], f"{movie['title']} {movie['description']}")

    def save(self):
        cache_dir = Path("cache")
        if not cache_dir.exists():
            cache_dir.mkdir(parents=True, exist_ok=True)

        with open(cache_dir / "index.pkl", "wb") as f:
            pickle.dump(self.index, f)

        with open(cache_dir / "docmap.pkl", "wb") as f:
            pickle.dump(self.docmap, f)

    def load(self):
        cache_dir = Path("cache")
        
        if not cache_dir.exists():
            raise FileNotFoundError(f"Cache directory '{cache_dir}' does not exist")

        index_file = cache_dir / "index.pkl"
        docmap_file = cache_dir / "docmap.pkl"

        if not index_file.exists():
            raise FileNotFoundError(f"Index file '{index_file}' does not exist")

        if not docmap_file.exists():
            raise FileNotFoundError(f"Docmap file '{docmap_file}' does not exist")

        with open(index_file, "rb") as f:
            self.index = pickle.load(f)

        with open(docmap_file, "rb") as f:
            self.docmap = pickle.load(f)
