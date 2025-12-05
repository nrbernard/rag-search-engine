#!/usr/bin/env python3

import argparse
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
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
