"""Evals: field extraction accuracy and retrieval hit@1 on labelled sample notices."""
import json
from contextlib import closing

import db
import extract
import retrieve

with closing(db.connect()) as con, con:
    cases = json.load(open("samples.json", encoding="utf-8"))
    ids = [extract.ingest(con, c["text"]) for c in cases]
    fields = hits = 0
    for case, notice_id in zip(cases, ids):
        got = db.notice(con, notice_id)
        fields += case["company"].lower() in got["company"].lower()
        fields += sorted(got["batches"]) == case["batches"]
        fields += got["deadline"] == case["deadline"]
        found = retrieve.search(con, case["query"], k=1)
        hits += bool(found) and found[0]["notice_id"] == notice_id
    print(f"field accuracy: {fields}/{len(cases) * 3}")
    print(f"retrieval hit@1: {hits}/{len(cases)}")
