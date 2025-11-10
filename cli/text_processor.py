import string
from typing import List
from pathlib import Path
from nltk.stem import PorterStemmer

class TextProcessor:
    def __init__(self):
        stopwords_path = Path(__file__).parent.parent / 'data' / 'stopwords.txt'

        with open(stopwords_path, 'r') as f:
            self.stop_words = f.read().splitlines()  

    def process(self, query: str) -> List[str]:
        query = query.lower()
        query = query.translate(str.maketrans('', '', string.punctuation))

        tokens = [t for t in query.split() if t]
        tokens = [t for t in tokens if t not in self.stop_words]

        stems = [self._stem(t) for t in tokens]
        stems = self._remove_duplicates(stems)
        return stems 

    def _stem(self, word: str) -> str:
        stemmer = PorterStemmer()

        return stemmer.stem(word)

    def _remove_duplicates(self, tokens: List[str]) -> List[str]:
        return list(set(tokens))
