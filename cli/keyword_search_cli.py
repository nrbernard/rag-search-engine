#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

# Add project root to Python path when running as script
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

BM25_K1 = 1.5
BM25_B = 0.75


def main() -> None:
    from cli.inverted_index import InvertedIndex
    from cli.text_processor import TextProcessor

    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    subparsers.add_parser("build", help="Build the inverted index")

    tf_parser = subparsers.add_parser(
        "tf", help="Calculate the term frequency of a term in a document"
    )
    tf_parser.add_argument("doc_id", type=int, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Term")

    idf_parser = subparsers.add_parser(
        "idf", help="Get the inverse document frequency for a term"
    )
    idf_parser.add_argument("term", type=str, help="Term")

    tfidf_parser = subparsers.add_parser(
        "tfidf", help="Get the term frequency–inverse document frequency for a term"
    )
    tfidf_parser.add_argument("doc_id", type=int, help="Document ID")
    tfidf_parser.add_argument("term", type=str, help="Term")

    bm25_idf_parser = subparsers.add_parser(
        "bm25idf", help="Get BM25 IDF score for a given term"
    )
    bm25_idf_parser.add_argument("term", type=str, help="Term")

    bm25_tf_parser = subparsers.add_parser(
        "bm25tf", help="Get BM25 TF score for a given document ID and term"
    )
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument(
        "k1", type=float, nargs="?", default=BM25_K1, help="Tunable BM25 K1 parameter"
    )
    bm25_tf_parser.add_argument(
        "b", type=float, nargs="?", default=BM25_B, help="Tunable BM25 b parameter"
    )

    bm25search_parser = subparsers.add_parser(
        "bm25search", help="Search movies using full BM25 scoring"
    )
    bm25search_parser.add_argument("query", type=str, help="Search query")
    bm25search_parser.add_argument(
        "limit",
        type=int,
        nargs="?",
        default=5,
        help="Optional limit for number of returned results (defaults to 5)",
    )

    args = parser.parse_args()

    index = InvertedIndex()

    match args.command:
        case "search":
            text_processor = TextProcessor()
            query_tokens = text_processor.process(args.query)

            index.load()

            search_results: list = []
            for query_token in query_tokens:
                if len(search_results) >= 5:
                    break

                doc_ids = index.get_documents(query_token)
                for doc_id in doc_ids:
                    if len(search_results) >= 5:
                        break
                    search_results.append(index.docmap[doc_id])

            ordered_results = sorted(search_results, key=lambda x: x["id"])
            for idx, movie in enumerate(ordered_results[:5], start=1):
                print(f"{idx}. {movie['title']}")
            pass
        case "build":
            index.build()
            index.save()
        case "tf":
            index.load()
            tf = index.get_tf(args.doc_id, args.term)
            print(tf)
        case "idf":
            index.load()

            search_term = args.term
            idf = index.get_idf(search_term)
            print(f"Inverse document frequency of '{search_term}': {idf:.2f}")
        case "tfidf":
            index.load()

            search_term = args.term
            doc_id = args.doc_id
            tfidf = index.get_tfidf(doc_id, search_term)
            print(
                f"TF-IDF score of '{search_term}' in document '{doc_id}': {tfidf:.2f}"
            )
        case "bm25idf":
            index.load()

            search_term = args.term
            bm25_idf = index.get_bm25_idf(search_term)
            print(f"BM25 IDF score of '{search_term}': {bm25_idf:.2f}")
        case "bm25tf":
            index.load()

            search_term = args.term
            doc_id = args.doc_id
            bm25_tf = index.get_bm25_tf(doc_id, search_term, args.k1, args.b)
            print(
                f"BM25 TF score of '{search_term}' in document '{doc_id}': {bm25_tf:.2f}"
            )
        case "bm25search":
            index.load()

            results = index.bm25_search(args.query, args.limit)

            for result in results:
                print(
                    f"({result['id']}) {result['title']} - Score: {result['score']:.2f}"
                )
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
