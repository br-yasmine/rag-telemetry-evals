from pathlib import Path

from pypdf import PdfReader


RAW_PDF_DIR = Path(__file__).resolve().parents[1] / "data" / "raw_pdfs"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
SAMPLE_CHUNKS = 3


def load_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(pdf_path)
    page_text = []

    for page in reader.pages:
        page_text.append(page.extract_text() or "")

    return "\n".join(page_text)


def split_fixed_size(text: str, chunk_size: int, overlap: int) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    step = chunk_size - overlap

    # Fixed-size character chunking is intentionally naive: it ignores sentences,
    # paragraphs, tables, headings, and page boundaries, so chunks can start or end
    # mid-thought. That can hurt retrieval because related evidence may be split
    # apart or table rows can lose the context needed to interpret their values.
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size]
        if chunk:
            chunks.append(chunk)

    return chunks


def print_sample_chunks(samples: list[tuple[str, int, str]]) -> None:
    print(f"\nSample chunks ({len(samples)}):")

    for document_name, chunk_index, chunk in samples:
        print(f"\n--- {document_name} chunk {chunk_index} ({len(chunk)} chars) ---")
        print(chunk)


def main() -> None:
    pdf_paths = sorted(RAW_PDF_DIR.glob("*.pdf"))
    if not pdf_paths:
        raise SystemExit(f"No PDFs found in {RAW_PDF_DIR}")

    all_samples = []
    total_chunks = 0

    print(f"Loading PDFs from: {RAW_PDF_DIR}")
    print(f"Chunk size: {CHUNK_SIZE} chars")
    print(f"Overlap: {CHUNK_OVERLAP} chars\n")

    for pdf_path in pdf_paths:
        text = load_pdf_text(pdf_path)
        chunks = split_fixed_size(text, CHUNK_SIZE, CHUNK_OVERLAP)
        average_length = (
            sum(len(chunk) for chunk in chunks) / len(chunks) if chunks else 0
        )

        print(f"{pdf_path.name}")
        print(f"  extracted characters: {len(text)}")
        print(f"  chunks: {len(chunks)}")
        print(f"  average chunk length: {average_length:.1f}")

        total_chunks += len(chunks)
        remaining_samples = SAMPLE_CHUNKS - len(all_samples)
        for chunk_index, chunk in enumerate(chunks[:remaining_samples], start=1):
            all_samples.append((pdf_path.name, chunk_index, chunk))

    print(f"\nTotal documents: {len(pdf_paths)}")
    print(f"Total chunks: {total_chunks}")
    print_sample_chunks(all_samples)


if __name__ == "__main__":
    main()
