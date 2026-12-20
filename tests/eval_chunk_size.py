"""Compare chunk sizes by how often the right passage is retrieved.

    python tests/eval_chunk_size.py                 # provider from .env
    python tests/eval_chunk_size.py --provider local

Each question has a known section and a phrase the right passage must contain.
Only embeddings are used, so no text is generated.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.chunker import build_chunks, estimate_tokens  # noqa: E402
from utils.config import Settings  # noqa: E402
from utils.filing_parser import parse_filing  # noqa: E402
from utils.index import FilingIndex, GeminiEmbedder, LocalEmbedder  # noqa: E402
from utils.llm import GeminiClient  # noqa: E402

TOP = 5
# (question, Item or Note, phrase that must be in the retrieved chunk)
QUESTIONS = [
    ("How much did Apple spend on R&D?", "Item 7", "$45,765"),
    ("Why did research and development spending grow?", "Item 7", "R&D expense increased during 2026"),
    ("What was the total gross margin percentage?", "Item 7", "48.8%"),
    ("What could put pressure on profit margins?", "Item 1A", "gross margins vary significantly"),
    ("How did sales in China develop?", "Item 7", "Greater China net sales increased"),
    ("Does Apple depend on suppliers in other countries?", "Item 1A", "outsourcing partners"),
    ("How much debt is due in each of the coming years?", "Note 10", "Thereafter | 45,506"),
    ("How much stock did Apple buy back?", "Note 11", "repurchased 297 million shares"),
    ("How many people work at Apple?", "Item 1", "full-time equivalent employees"),
    ("What are the risks of a cyber attack?", "Item 1A", "malicious attacks"),
    ("What is the status of the Epic Games case?", "Item 3", "Epic"),
    ("How much cash does Apple hold?", "Item 7", "totaled $136.9 billion"),
    ("How do tariffs affect the company?", "Item 7", "new tariffs were announced"),
    ("What are earnings per diluted share?", "Note 3", "Diluted earnings per share"),
    ("How do currency movements affect results?", "Item 1A", "weakening of foreign currencies"),
]


def main() -> None:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--provider", choices=["gemini", "local"], default=settings.embedding_provider)
    parser.add_argument("--sizes", type=int, nargs="+", default=[300, 500, 800, 1000])
    args = parser.parse_args()

    embedder = LocalEmbedder() if args.provider == "local" else GeminiEmbedder(
        GeminiClient(settings.gemini_api_key, settings.gemini_model, settings.embedding_model),
        settings.embedding_model)
    blocks = parse_filing(settings.filing_path)
    for section, phrase in [(s, p) for _, s, p in QUESTIONS]:
        if not any(phrase in b.text and section in (b.location.section, b.location.part) for b in blocks):
            sys.exit(f'The expected phrase "{phrase}" is not in {section}')

    print(f"{len(QUESTIONS)} questions, embeddings: {embedder.name}")
    print(f"{'size':>5} {'chunks':>7} {'found in top ' + str(TOP):>15} {'mean rank score':>16} {'tokens returned':>16}")
    for size in args.sizes:
        index = FilingIndex(build_chunks(blocks, size), embedder, settings.index_dir)
        ranks, tokens, missed = [], 0, []
        for question, section, phrase in QUESTIONS:
            hits = index.search(question, TOP)
            tokens += sum(estimate_tokens(c.text) for c in hits)
            rank = next((i for i, c in enumerate(hits, 1) if phrase in c.text
                         and section in (c.location.section, c.location.part)), None)
            ranks.append(1 / rank if rank else 0.0)
            if rank is None:
                missed.append(question)
        found = f"{len(QUESTIONS) - len(missed)}/{len(QUESTIONS)}"
        print(f"{size:>5} {len(index.chunks):>7} {found:>15} {sum(ranks) / len(ranks):>16.2f} "
              f"{tokens // len(QUESTIONS):>16}")
        for question in missed:
            print(f"      missed: {question}")


if __name__ == "__main__":
    main()
