from cli.inverted_index import InvertedIndex


class TestInvertedIndex:
    def test_one_search_result(self):
        index = InvertedIndex()
        index.load()

        results = index.get_documents("merida")

        assert len(results) == 1
        movie = index.docmap[results[0]]
        assert movie["title"] == "Brave"

    def test_no_search_results(self):
        index = InvertedIndex()
        index.load()

        results = index.get_documents("jkl")

        assert len(results) == 0