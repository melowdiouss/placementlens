"""SQLite storage: notices, their chunks and embeddings, and a keyword index."""
import json
import os
import sqlite3

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS notices(
  id INTEGER PRIMARY KEY, raw TEXT UNIQUE, company TEXT, role TEXT,
  batches TEXT, stipend TEXT, deadline TEXT, links TEXT);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY, notice_id INTEGER, text TEXT, embedding BLOB);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text);
"""


def connect():
    con = sqlite3.connect(os.getenv("DB_PATH", "notices.db"))
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def find(con, raw):
    row = con.execute("SELECT id FROM notices WHERE raw=?", (raw,)).fetchone()
    return row["id"] if row else None


def add_notice(con, raw, info, chunks, vectors):
    cur = con.execute(
        "INSERT INTO notices(raw,company,role,batches,stipend,deadline,links) VALUES(?,?,?,?,?,?,?)",
        (raw, info["company"], info["role"], json.dumps(info["batches"]), info["stipend"],
         info["deadline"], json.dumps(info["links"])))
    notice_id = cur.lastrowid
    for text, vector in zip(chunks, vectors):
        chunk = con.execute("INSERT INTO chunks(notice_id,text,embedding) VALUES(?,?,?)",
                            (notice_id, text, np.asarray(vector, dtype=np.float32).tobytes()))
        con.execute("INSERT INTO chunks_fts(rowid,text) VALUES(?,?)", (chunk.lastrowid, text))
    return notice_id


def notice(con, notice_id):
    row = con.execute("SELECT id,company,role,batches,stipend,deadline,links FROM notices WHERE id=?",
                      (notice_id,)).fetchone()
    if not row:
        return None
    data = dict(row)
    data["batches"] = json.loads(data["batches"])
    data["links"] = json.loads(data["links"])
    return data
