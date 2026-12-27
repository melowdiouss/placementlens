"""All Gemini calls live here."""
import os

from google import genai
from google.genai import types

CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.6-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
_client = None


def client():
    global _client
    if _client is None:
        _client = genai.Client()  # reads GEMINI_API_KEY
    return _client


def embed(texts, task):
    """task is RETRIEVAL_DOCUMENT for jobs, RETRIEVAL_QUERY for searches."""
    result = client().models.embed_content(
        model=EMBED_MODEL, contents=texts,
        config=types.EmbedContentConfig(task_type=task, output_dimensionality=768))
    return [e.values for e in result.embeddings]
