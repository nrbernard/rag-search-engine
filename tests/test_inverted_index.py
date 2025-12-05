from cli.inverted_index import InvertedIndex


class TestInvertedIndex:
    def test_build(self):
        index = InvertedIndex()
        index.build(
            [
                {"id": 1, "title": "Test", "description": "Test movie"},
                {"id": 2, "title": "Another Test", "description": "Another test movie"},
            ]
        )

        assert index.index["test"] == [1, 2]
        assert index.index["movi"] == [1, 2]
        assert index.index["anoth"] == [2]
        assert index.docmap[1]["id"] == 1
        assert index.docmap[1]["title"] == "Test"
        assert index.docmap[1]["description"] == "Test movie"
        assert index.docmap[2]["id"] == 2
        assert index.docmap[2]["title"] == "Another Test"
        assert index.docmap[2]["description"] == "Another test movie"
        assert index.term_frequencies[1]["test"] == 2
        assert index.term_frequencies[1]["movi"] == 1
        assert index.term_frequencies[2]["test"] == 2
        assert index.term_frequencies[2]["movi"] == 1
        assert index.term_frequencies[2]["anoth"] == 2
        assert index.doc_lengths[1] == 3
        assert index.doc_lengths[2] == 5

    def test_search_results(self):
        index = InvertedIndex()
        index.load()

        results = index.get_documents("grizzly")

        assert len(results) == 19

    def test_no_search_results(self):
        index = InvertedIndex()
        index.load()

        results = index.get_documents("jkl")

        assert len(results) == 0

    def test_term_frequency(self):
        index = InvertedIndex()
        index.load()

        assert index.get_tf(424, "bear") == 1
        assert index.get_tf(424, "trapper") == 4

    def test_inverse_document_frequency(self):
        index = InvertedIndex()
        index.load()

        assert index.get_idf("grizzly") == 5.521660897864913
        assert index.get_idf("actor") == 3.286284554564317
        assert index.get_idf("man") == 0.7637696248591573

    def test_tfidf(self):
        index = InvertedIndex()
        index.load()

        assert index.get_tfidf(424, "trapper") == 24.129946086523614
        assert index.get_tfidf(424, "push") == 2.1355771540128057

    def test_bm25_idf(self):
        index = InvertedIndex()
        index.load()

        assert index.get_bm25_idf("grizzly") == 5.546978705849202
        assert index.get_bm25_idf("actor") == 3.2889619323350336
        assert index.get_bm25_idf("go") == 0.6036892886320763

    def test_bm25_tf(self):
        index = InvertedIndex()
        index.load()

        assert index.get_bm25_tf(1, "anbuselvan") == 2.346487733837982
        assert index.get_bm25_tf(1, "maya") == 2.2366163591718964
        assert index.get_bm25_tf(1, "police") == 2.089835435010646
        assert index.get_bm25_tf(1, "cheese") == 0.0

    def test_bm25_search(self):
        index = InvertedIndex()
        index.load()

        limit = 5
        space_adventure_results = index.bm25_search("space adventure", limit)
        assert len(space_adventure_results) == limit
        assert space_adventure_results[0]["id"] == 1763
        assert space_adventure_results[0]["score"] == 10.646966140726114
        assert space_adventure_results[0]["title"] == "Space Ace"
        assert space_adventure_results[1]["id"] == 841
        assert space_adventure_results[1]["score"] == 9.53298342780713
        assert (
            space_adventure_results[1]["title"]
            == "The Adventures of the Galaxy Rangers"
        )
        assert space_adventure_results[2]["id"] == 4946
        assert space_adventure_results[2]["score"] == 9.11508454414513
        assert space_adventure_results[2]["title"] == "Titanfall"

        space_adventure_results = index.bm25_search("animated family", limit)
        assert space_adventure_results[0]["id"] == 2929
        assert space_adventure_results[0]["score"] == 7.350506918867561
        assert space_adventure_results[0]["title"] == "Gakuen Alice"
        assert space_adventure_results[1]["id"] == 2275
        assert space_adventure_results[1]["score"] == 7.138273578350478
        assert space_adventure_results[1]["title"] == "Day of the Animals"
        assert space_adventure_results[2]["id"] == 1907
        assert space_adventure_results[2]["score"] == 6.911450147677749
        assert space_adventure_results[2]["title"] == "Fantastic Mr. Fox"
