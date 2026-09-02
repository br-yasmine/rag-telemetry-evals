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


def build_chunk_records(
    raw_pdf_dir: Path = RAW_PDF_DIR,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict[str, object]]:
    pdf_paths = sorted(raw_pdf_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in {raw_pdf_dir}")

    records = []
    for pdf_path in pdf_paths:
        text = load_pdf_text(pdf_path)
        chunks = split_fixed_size(text, chunk_size, overlap)

        for chunk_index, chunk in enumerate(chunks, start=1):
            records.append(
                {
                    "document": pdf_path.name,
                    "chunk_index": chunk_index,
                    "chunk_size": chunk_size,
                    "chunk_overlap": overlap,
                    "text": chunk,
                    "text_length": len(chunk),
                    "document_text_length": len(text),
                }
            )

    return records


def print_sample_chunks(samples: list[tuple[str, int, str]]) -> None:
    print(f"\nSample chunks ({len(samples)}):")

    for document_name, chunk_index, chunk in samples:
        print(f"\n--- {document_name} chunk {chunk_index} ({len(chunk)} chars) ---")
        print(chunk)


def main() -> None:
    try:
        chunk_records = build_chunk_records()
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error

    documents = sorted({record["document"] for record in chunk_records})
    all_samples = []

    print(f"Loading PDFs from: {RAW_PDF_DIR}")
    print(f"Chunk size: {CHUNK_SIZE} chars")
    print(f"Overlap: {CHUNK_OVERLAP} chars\n")

    for document in documents:
        document_records = [
            record for record in chunk_records if record["document"] == document
        ]
        chunks = [str(record["text"]) for record in document_records]
        average_length = (
            sum(len(chunk) for chunk in chunks) / len(chunks) if chunks else 0
        )
        extracted_characters = document_records[0]["document_text_length"]

        print(document)
        print(f"  extracted characters: {extracted_characters}")
        print(f"  chunks: {len(chunks)}")
        print(f"  average chunk length: {average_length:.1f}")

        remaining_samples = SAMPLE_CHUNKS - len(all_samples)
        for record in document_records[:remaining_samples]:
            all_samples.append(
                (str(record["document"]), int(record["chunk_index"]), str(record["text"]))
            )

    print(f"\nTotal documents: {len(documents)}")
    print(f"Total chunks: {len(chunk_records)}")
    print_sample_chunks(all_samples)


if __name__ == "__main__":
    main()
