from pathlib import Path

import chromadb


class PaperStore:
    """The local library: chunks of ingested papers in a Chroma collection."""

    def __init__(self, path: Path):
        self._col = chromadb.PersistentClient(path=str(path)).get_or_create_collection("papers")

    def add(self, arxiv_id: str, title: str, chunks: list[str]) -> None:
        self._col.upsert(
            ids=[f"{arxiv_id}-{i}" for i in range(len(chunks))],
            documents=chunks,
            metadatas=[{"arxiv_id": arxiv_id, "title": title, "chunk": i}
                       for i in range(len(chunks))],
        )

    def query(self, text: str, top_k: int = 6, paper_ids: list[str] | None = None) -> list[dict]:
        where = {"arxiv_id": {"$in": paper_ids}} if paper_ids else None
        res = self._col.query(query_texts=[text], n_results=top_k, where=where)
        return [
            {"paper": m["title"], "arxiv_id": m["arxiv_id"], "chunk": m["chunk"],
             "relevance": round(1 - d, 3), "text": doc}
            for doc, m, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def list_papers(self) -> list[dict]:
        titles = {}
        for m in self._col.get(include=["metadatas"])["metadatas"]:
            titles.setdefault(m["arxiv_id"], m["title"])
        return [{"id": k, "title": v} for k, v in titles.items()]