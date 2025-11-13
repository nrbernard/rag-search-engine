from cli.inverted_index import InvertedIndex


movies = [{ "id": 1, "title": "Test", "description": "Test movie"}]
class TestInvertedIndex:
    def test_build(self):
        index = InvertedIndex()
        index.build(movies)

        assert index.index is not None
        assert index.docmap is not None

    def test_one_search_result(self):
        index = InvertedIndex()
        index.build(movies)

        results = index.get_documents("test")

        assert len(results) == 1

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