#!/usr/bin/env python3

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    args = parser.parse_args()

    match args.command:
        case "search":
            search_query = args.query
            print(f"Searching for: {search_query}")

            movies = json.load(open("data/movies.json"))["movies"]
            search_results = [movie for movie in movies if search_query in movie["title"]]
            ordered_results = sorted(search_results, key=lambda x: x["id"])
            for idx, movie in enumerate(ordered_results[:5], start=1):
                print(f"{idx}. {movie['title']}")
            pass
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()