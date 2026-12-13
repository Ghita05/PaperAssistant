from pathlib import Path

from mcp.server.mcpserver import MCPServer

from rag import sources
from rag.chunking import chunk, strip_references
from rag.store import PaperStore

DATA = Path(__file__).parent / "data"
PDFS = DATA / "pdfs"
PDFS.mkdir(parents=True, exist_ok=True)

mcp = MCPServer("paper-assistant")
store = PaperStore(DATA / "chroma")

ASPECTS = {
    "method": "proposed method, approach, architecture",
    "data": "dataset, benchmark, experimental setup",
    "results": "results, performance, findings, comparison with baselines",
    "limitations": "limitations, future work",
}


@mcp.tool()
def search_arxiv(query: str, max_results: int = 5) -> list[dict]:
    """Search arXiv for papers matching the query, most relevant first."""
    return [{k: v for k, v in p.items() if k != "pdf_url"} | {"abstract": p["abstract"][:800]}
            for p in sources.search(query, max_results)]


@mcp.tool()
def ingest_paper(arxiv_id: str) -> str:
    """Download an arXiv paper, split it into chunks and store it for Q&A."""
    paper = sources.get_papers([arxiv_id])[0]
    text = sources.download_text(paper["pdf_url"], PDFS / f"{arxiv_id}.pdf")
    chunks = chunk(strip_references(text))
    store.add(arxiv_id, paper["title"], chunks)
    return f"Ingested '{paper['title']}' as {len(chunks)} chunks."


@mcp.tool()
def list_library() -> list[dict]:
    """List the papers already ingested into the local library."""
    return store.list_papers()


@mcp.tool()
def ask_papers(question: str, paper_ids: list[str] | None = None, top_k: int = 6) -> list[dict]:
    """Find the passages in the library most relevant to a question, with citations."""
    return store.query(question, top_k, paper_ids)


@mcp.tool()
def compare_papers(paper_ids: list[str], per_aspect: int = 2) -> list[dict]:
    """Structured view of 2-4 ingested papers: abstract plus method, data, results, limitations."""
    meta = {p["id"].split("v")[0]: p for p in sources.get_papers(paper_ids)}
    out = []
    for pid in paper_ids:
        p = meta.get(pid.split("v")[0], {})
        entry = {"arxiv_id": pid, "title": p.get("title"), "abstract": p.get("abstract")}
        for aspect, q in ASPECTS.items():
            entry[aspect] = [{"chunk": r["chunk"], "text": r["text"]}
                             for r in store.query(q, per_aspect, [pid])]
        out.append(entry)
    return out


if __name__ == "__main__":
    mcp.run()