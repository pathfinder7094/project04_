"""GET /api/qa/examples: /qa example questions the current corpus backs, picked by the server.

Candidates are qa/example_questions.json (questions on training-split documents, never Dev or Final: evaluation contamination).
One is offered only when the search a click on it runs (top_k 3, no domain, relevance floor, no fixed retry) returns its
own document: a question that finds only other documents (e.g. another company's filing) would show a wrong answer.
"""

import json
from pathlib import Path

import httpx

import corpus
import rag

TOP_K = 3  # what the /qa page sends with an example
CANDIDATES = json.loads((Path(__file__).parent / "qa" / "example_questions.json").read_text(encoding="utf-8"))


async def pick(client: httpx.AsyncClient) -> dict:
    # shortcut: no cache; BM25 for 10 questions takes ~20 ms a page view. With LIVE_RETRIEVAL=hybrid each view embeds and
    # searches Qdrant once per question: cache by corpus version then.
    examples = []
    for row in CANDIDATES:
        got = await rag.hybrid_retrieve(client, row["question"], None, TOP_K, qdrant=rag.live_qdrant(), floor=rag.relevance_floor())
        if any(p.doc_id == row["doc_id"] for p in got.passages):
            examples.append({"question": row["question"], "domain_tag": row["domain_tag"]})
    return {"corpus_version": corpus.searched(), "candidates": len(CANDIDATES), "examples": examples}
