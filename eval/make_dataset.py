"""Helper CLI to add your own 30-50 ground-truth Q&A entries to `eval/qa_dataset.json`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DATASET_PATH = Path(__file__).resolve().parent / "qa_dataset.json"


def load_dataset(path: Path = DATASET_PATH) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def save_dataset(entries: list[dict], path: Path = DATASET_PATH) -> None:
    path.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def add_entry(
    question: str,
    gold_answer: str,
    doc: str,
    evidence_page: int,
    answerable: bool,
    path: Path = DATASET_PATH,
) -> dict:
    entries = load_dataset(path)
    next_id = f"q{len(entries) + 1:02d}"
    item = {
        "id": next_id,
        "question": question.strip(),
        "gold_answer": gold_answer.strip(),
        "doc": doc.strip(),
        "evidence_page": int(evidence_page),
        "answerable": bool(answerable),
    }
    entries.append(item)
    save_dataset(entries, path)
    return item


def interactive_loop() -> None:
    print(f"Interactive Dataset Builder ({DATASET_PATH})")
    print("Tip: Add 30-50 balanced answerable & unanswerable questions. Press Ctrl+C or empty question to stop.\n")
    while True:
        q = input("Question (blank to quit): ").strip()
        if not q:
            break
        ans_flag = input("Is it answerable from the docs? [Y/n]: ").strip().lower()
        answerable = ans_flag != "n"
        if answerable:
            doc = input("Evidence filename (e.g. campus_research_policy_2026.pdf): ").strip()
            page_raw = input("Evidence page number (1-based integer): ").strip()
            page = int(page_raw) if page_raw.isdigit() else 1
            gold = input("Gold reference answer: ").strip()
        else:
            doc = ""
            page = 0
            gold = "The uploaded documents do not contain this information."

        created = add_entry(q, gold, doc, page, answerable)
        print(f"Saved {created['id']} (total entries: {len(load_dataset())})\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Add evaluation Q&A entries to eval/qa_dataset.json.")
    parser.add_argument("--question", help="Question text (non-interactive mode)")
    parser.add_argument("--gold", help="Gold answer text")
    parser.add_argument("--doc", default="", help="Source filename")
    parser.add_argument("--page", type=int, default=1, help="Evidence page number")
    parser.add_argument("--unanswerable", action="store_true", help="Mark entry as answerable=false")
    args = parser.parse_args()

    if args.question:
        gold = args.gold or (
            "The uploaded documents do not contain this information."
            if args.unanswerable
            else ""
        )
        item = add_entry(
            question=args.question,
            gold_answer=gold,
            doc="" if args.unanswerable else args.doc,
            evidence_page=0 if args.unanswerable else args.page,
            answerable=not args.unanswerable,
        )
        print(f"Added {item['id']}: {item['question']}")
    else:
        interactive_loop()


if __name__ == "__main__":
    main()
