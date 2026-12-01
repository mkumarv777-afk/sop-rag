"""Step 3: load the SOP markdown files and split them into section-level chunks."""
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def load_documents(raw_dir: Path = RAW_DIR) -> dict[str, str]:
    """Return {filename: full markdown text} for every .md file in raw_dir."""
    # TODO 1: loop over raw_dir.glob("*.md") in sorted order (stable chunk IDs between runs)
    # TODO 2: read each file as UTF-8 text
    # TODO 3: key by the bare filename (e.g. "pump_p101_maintenance.md") — the golden set's gold_doc uses this
    docs: dict[str, str] = {}
    for path in sorted(raw_dir.glob("*.md")):
        docs[path.name] = path.read_text(encoding="utf-8")
    return docs

def chunk_document(doc_name: str, text: str) -> list[dict[str, str]]:
    """Split one SOP into one chunk per '## ' section.

    Each chunk: {"id", "doc", "section", "text"}.
    """
    # TODO 1: grab the title from the first "# " line (you'll need it in TODO 4)
    # TODO 2: split the text on lines starting with "## "
    # TODO 3: section = heading text without "## " (e.g. "2. Bearing lubrication") — must match gold_section exactly
    # TODO 4: text = title + heading + body, so a chunk about "Vibration limits" still says "P-101"
    # TODO 5: id = f"{doc_name}::{section}" (unique, readable)
    # TODO 6: skip anything before the first "## " (it's only the title)
    chunks: list[dict[str, str]] = []
    lines = text.splitlines()
    title = next(
        (line.removeprefix("# ") for line in lines if line.startswith("# ")),
        None,
    )
    if title is None:
        title = ""
    for piece in text.split("\n## ")[1:]:
        heading, _, body = piece.partition("\n")
        chunks.append({
            "id": f"{doc_name}::{heading}",
            "doc": doc_name,
            "section": heading,
            "text": f"{title}\n## {heading}\n{body}".strip(),
        })
    return chunks


if __name__ == "__main__":
    chunks = [c for name, text in load_documents().items() for c in chunk_document(name, text)]
    assert len(chunks) == 20, len(chunks)  # 5 docs x 4 sections
    assert len({c["id"] for c in chunks}) == 20, "duplicate ids"
    assert any(c["section"] == "2. Bearing lubrication" for c in chunks)
    assert all("## " not in c["section"] for c in chunks)
    print(chunks[0])
    print("ok:", len(chunks), "chunks")
