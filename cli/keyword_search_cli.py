#!/usr/bin/env python3

import argparse
import json

from inverted_index import InvertedIndex
from text_processor import TextProcessor

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    subparsers.add_parser("build", help="Build the inverted index")

    args = parser.parse_args()

    match args.command:
        case "search":
            text_processor = TextProcessor()
            query_tokens= text_processor.process(args.query)

            movies = json.load(open("data/movies.json"))["movies"]
            search_results = []
            for movie in movies:
                title_tokens = text_processor.process(movie["title"])
                if any(qt in tt for qt in query_tokens for tt in title_tokens):
                    search_results.append(movie)
            ordered_results = sorted(search_results, key=lambda x: x["id"])
            for idx, movie in enumerate(ordered_results[:5], start=1):
                print(f"{idx}. {movie['title']}")
            pass
        case "build":
            index = InvertedIndex()
            index.build()
            index.save()

            result = index.get_documents('merida')
            print(f"First document token for 'merida' = {result[0]}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()