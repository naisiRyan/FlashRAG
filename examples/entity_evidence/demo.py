"""Compare SQLite BM25 and the optional graph on the same Top-2 evidence budget."""

import json
import re
import sqlite3
from pathlib import Path

from flashrag.entity_evidence import EntityEvidenceGraph


def main():
    folder = Path(__file__).resolve().parent
    corpus_path = folder / "corpus.jsonl"
    docs = [json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines()]
    by_id = {doc["id"]: doc for doc in docs}
    graph = EntityEvidenceGraph(corpus_path, folder / "entities.json")
    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE passages USING fts5(id UNINDEXED, contents)")
    db.executemany("INSERT INTO passages VALUES (?, ?)", [(d["id"], d["contents"]) for d in docs])
    cases = [
        ("Starling battery supplier", {"design", "purchase"}),
        ("Aster camera manufacturer", {"optic", "lens"}),
        ("Workshop hours", {"hours"}),
    ]
    totals = [0, 0]
    for question, gold in cases:
        terms = " OR ".join(re.findall(r"[A-Za-z]+", question))
        rows = db.execute(
            "SELECT id, bm25(passages) FROM passages WHERE passages MATCH ? ORDER BY 2, id LIMIT 2",
            (terms,),
        ).fetchall()
        seeds = [by_id[doc_id] for doc_id, _ in rows]
        mixed, _ = graph.fuse(seeds, [-score for _, score in rows], limit=2)
        print(question)
        for index, (label, results) in enumerate([("BM25", seeds), ("BM25 + entity", mixed)]):
            ids = [doc["id"] for doc in results]
            complete = gold.issubset(ids)
            totals[index] += int(complete)
            print(f"  {label:14} {ids}  complete evidence: {complete}")
        for doc in mixed:
            if doc["entity_evidence"]["via"]:
                print("  evidence path:", doc["id"], doc["entity_evidence"]["via"])
    db.close()
    print(f"All required passages @2: BM25 {totals[0]}/{len(cases)}, mixed {totals[1]}/{len(cases)}")


if __name__ == "__main__":
    main()
