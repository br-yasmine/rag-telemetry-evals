from pathlib import Path
from urllib.request import urlretrieve


RAW_PDF_DIR = Path(__file__).resolve().parents[1] / "data" / "raw_pdfs"

SOURCES = [
    {
        "filename": "2024.naacl-long.20.pdf",
        "source": "ACL Anthology",
        "url": "https://aclanthology.org/2024.naacl-long.20.pdf",
    },
    {
        "filename": "2025.emnlp-industry.54.pdf",
        "source": "ACL Anthology",
        "url": "https://aclanthology.org/2025.emnlp-industry.54.pdf",
    },
    {
        "filename": "2025.ijcnlp-long.56.pdf",
        "source": "ACL Anthology",
        "url": "https://aclanthology.org/2025.ijcnlp-long.56.pdf",
    },
    {
        "filename": "2309.15217v2.pdf",
        "source": "arXiv 2309.15217v2",
        "url": "https://arxiv.org/pdf/2309.15217v2",
    },
    {
        "filename": "2501.00269v1.pdf",
        "source": "arXiv 2501.00269v1",
        "url": "https://arxiv.org/pdf/2501.00269v1",
    },
]


def main() -> None:
    RAW_PDF_DIR.mkdir(parents=True, exist_ok=True)

    for source in SOURCES:
        output_path = RAW_PDF_DIR / source["filename"]
        if output_path.exists():
            print(f"exists: {output_path}")
            continue

        print(f"downloading: {source['url']} -> {output_path}")
        urlretrieve(source["url"], output_path)


if __name__ == "__main__":
    main()
