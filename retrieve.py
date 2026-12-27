"""Hybrid retrieval: embeddings plus keyword search, merged with reciprocal rank fusion."""
import re

import numpy as np

import llm


def fuse(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for position, item in enumerate(ranking):
            scores[item] = scores.get(item, 0) + 1 / (k + position + 1)
    return sorted(scores, key=scores.get, reverse=True)


def search(con, query, k=4):
    rows = {r["id"]: r for r in con.execute("SELECT * FROM chunks")}
    if not rows:
        return []
    q = np.asarray(llm.embed([query], "RETRIEVAL_QUERY")[0], dtype=np.float32)

    def cosine(i):
        v = np.frombuffer(rows[i]["embedding"], dtype=np.float32)
        return float(v @ q / (np.linalg.norm(v) * np.linalg.norm(q) + 1e-9))

    semantic = sorted(rows, key=cosine, reverse=True)[:20]
    words = re.findall(r"\w+", query)
    keyword = []
    if words:
        match = " OR ".join(f'"{w}"' for w in words)
        keyword = [r[0] for r in con.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT 20", (match,))]
    return [{"notice_id": rows[i]["notice_id"], "text": rows[i]["text"]}
            for i in fuse([semantic, keyword])[:k]]
