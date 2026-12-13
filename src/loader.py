"""Load supported document formats as ordinary text."""
from pathlib import Path
from pypdf import PdfReader


def load_document(path: str | Path) -> str:
    """Return text from a .txt or .pdf file, with helpful errors."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Document not found: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix == ".txt":
        return file_path.read_text(encoding="utf-8").strip()
    if suffix == ".pdf":
        try:
            text = "\n".join(page.extract_text() or "" for page in PdfReader(file_path).pages)
        except Exception as exc:
            raise ValueError(f"Could not read PDF {file_path.name}: {exc}") from exc
        if not text.strip():
            raise ValueError(f"PDF contains no extractable text: {file_path.name}")
        return text.strip()
    raise ValueError("Only .txt and .pdf files are supported.")


def load_documents(directory: str | Path) -> dict[str, str]:
    """Load all supported files; one bad file should not hide the others."""
    folder = Path(directory)
    if not folder.is_dir():
        raise FileNotFoundError(f"Data directory not found: {folder}")
    documents: dict[str, str] = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in {".txt", ".pdf"}:
            documents[path.name] = load_document(path)
    if not documents:
        raise ValueError(f"No .txt or .pdf documents found in {folder}")
    return documents
