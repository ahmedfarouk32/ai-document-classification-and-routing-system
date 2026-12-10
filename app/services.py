"""Connects the team's AI services (ai_services/) to the pipeline.

summary, sentiment and duplicates run on every new document and show on its result card;
search is its own page (/api/search). Each service is connected on its own: if one fails to load,
its box shows the error and the others still work. Priority and explanation are not built yet.
"""
import sys
from pathlib import Path

AI_DIR = Path(__file__).resolve().parents[1] / "ai_services"
status = {}          # service -> "connected" or the load error
_search = {}


def _try(name, connect):
    try:
        connect()
        status[name] = "connected"
    except Exception as e:  # shown in /api/health and on the result card
        status[name] = f"failed to load: {e!r}"


def connect_all():
    sys.path.insert(0, str(AI_DIR))
    from smartdoc.pipeline import register_service

    def summary():
        from summarization_service import summarize_document
        register_service("summary", lambda text, result: summarize_document(text, num_sents=3))

    def sentiment():
        from sentiment_service import predict_sentiment
        register_service("sentiment", lambda text, result: predict_sentiment(text))

    def duplicates():
        from duplicate_service import find_duplicates

        def top(text, result):
            return [{"doc_id": d["doc_id"], "label": d["label"], "score": round(float(d["score"]), 3),
                     "snippet": d["snippet"][:160]} for d in find_duplicates(text)[:3]]
        register_service("duplicates", top)

    def search():
        from search_service import df, semantic_search
        _search["fn"], _search["size"] = semantic_search, len(df)

    for name, fn in [("summary", summary), ("sentiment", sentiment), ("duplicates", duplicates), ("search", search)]:
        _try(name, fn)


def search(query, top_k=5):
    if "fn" not in _search:
        raise RuntimeError(status.get("search", "Search is still loading."))
    return [{"doc_id": str(r["doc_id"]), "label": r["label"], "score": round(float(r["score"]), 3),
             "snippet": r["snippet"]} for r in _search["fn"](query, top_k=top_k)]
