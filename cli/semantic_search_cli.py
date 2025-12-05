#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path


# Add project root to Python path when running as script
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


def main():
    from cli.lib.semantic_search import (
        verify_model,
        embed_text,
        verify_embeddings,
        embed_query_text,
        SemanticSearch,
    )

    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="Displays the model information")

    embed_text_parser = subparsers.add_parser(
        "embed_text", help="Generates an embedding for the text"
    )
    embed_text_parser.add_argument("text", type=str, help="Text")

    subparsers.add_parser("verify_embeddings", help="Verify embeddings")

    embed_query_parser = subparsers.add_parser(
        "embedquery", help="Generates an embedding for the query"
    )
    embed_query_parser.add_argument("query", type=str, help="Query")

    search_parser = subparsers.add_parser("search", help="Search documents")
    search_parser.add_argument("query", type=str, help="Query")
    search_parser.add_argument(
        "--limit", type=int, default=5, help="Maximum number of results to return"
    )

    chunk_parser = subparsers.add_parser("chunk", help="Chunk text")
    chunk_parser.add_argument("text", type=str, help="Text")
    chunk_parser.add_argument("--chunk-size", type=int, default=200, help="Chunk size")
    chunk_parser.add_argument("--overlap", type=int, help="Overlap in number of words")

    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
        case "embed_text":
            embed_text(args.text)
        case "verify_embeddings":
            verify_embeddings()
        case "embedquery":
            embed_query_text(args.query)
        case "search":
            search = SemanticSearch()

            documents = json.load(open("data/movies.json"))["movies"]
            search.load_or_create_embeddings(documents)

            results = search.search(args.query, args.limit)
            for idx, result in enumerate(results, start=1):
                print(f"{idx}. {result['title']} (score: {result['score']:.2f})")
                print(f"    {result['description'][:100]}...")
        case "chunk":
            raw_text: str = args.text
            words = raw_text.split(" ")
            chunks = []

            for i in range(0, len(words), args.chunk_size):
                start_index = i if i <= args.overlap else i - args.overlap
                end_index = start_index + args.chunk_size
                chunk = " ".join(words[start_index:end_index])
                chunks.append(chunk)

            print(f"Chunking {len(raw_text)} characters")
            for idx, chunk in enumerate(chunks, start=1):
                print(f"{idx}. {chunk}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
