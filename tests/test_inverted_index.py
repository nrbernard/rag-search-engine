from cli.inverted_index import InvertedIndex


movies = [
    { "id": 1, "title": "Test", "description": "Test movie" },
    { "id": 2, "title": "Another Test", "description": "Another test movie" }
]

class TestInvertedIndex:
    def test_build(self):
        index = InvertedIndex()
        index.build(movies)

        assert index.index["test"] == [1, 2]
        assert index.index["movi"] == [1, 2]
        assert index.index["anoth"] == [2]
        assert index.docmap[1] == "Test Test movie"
        assert index.docmap[2] == "Another Test Another test movie"
        assert index.term_frequencies[1]["test"] == 2
        assert index.term_frequencies[1]["movi"] == 1
        assert index.term_frequencies[2]["test"] == 2
        assert index.term_frequencies[2]["movi"] == 1
        assert index.term_frequencies[2]["anoth"] == 2

    def test_search_results(self):
        index = InvertedIndex()
        index.build(movies)

        results = index.get_documents("test")

        assert len(results) == 2

    def test_no_search_results(self):
        index = InvertedIndex()
        index.build(movies)

        results = index.get_documents("jkl")

        assert len(results) == 0

    def test_term_frequency(self):
        index = InvertedIndex()
        index.build(movies)

        count = index.get_tf(1, "test")

        assert count == 2