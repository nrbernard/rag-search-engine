from cli.inverted_index import InvertedIndex


class TestInvertedIndex:
    def test_add_document(self):
        index = InvertedIndex()

        index.add_document(1, "Hello to the World!")

        assert index.index == {
            'hello': [1],
            'world': [1],
        }
        assert index.docmap == {
            1: "Hello to the World!",
        }
