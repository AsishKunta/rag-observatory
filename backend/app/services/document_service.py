"""Service layer for document ingestion and local storage."""

from pathlib import Path, PureWindowsPath
from typing import List
from pypdf import PdfReader
from app.config.settings import settings

PDF_SIGNATURE = b"%PDF-"
# Ends every page in extracted text, so citations can say which page a passage is
# on. The form feed is what other PDF text tools use too.
PAGE_END = "\f"


class InvalidUploadError(ValueError):
    """Raised when an uploaded file is unsafe or not a PDF."""


def safe_pdf_filename(file_name: str | None) -> str:
    """Reduce a client-supplied filename to a safe bare ``.pdf`` name.

    Client filenames are untrusted: they may contain ``../`` segments,
    absolute paths, or Windows-style separators. Only the final path
    component is kept, so a file can never be written outside the upload
    directory.
    """
    # PureWindowsPath splits on both "/" and "\\", covering either OS's paths.
    name = PureWindowsPath(file_name or "").name.strip()
    if name in {"", ".", ".."} or "\x00" in name:
        raise InvalidUploadError("A valid file name is required.")
    if not name.lower().endswith(".pdf"):
        raise InvalidUploadError("Only .pdf files are supported.")
    return name


class DocumentService:
    def save_pdf(self, file_name: str, content: bytes) -> str:
        """Validate and save an uploaded PDF to the local storage directory."""
        safe_name = safe_pdf_filename(file_name)
        if not content.startswith(PDF_SIGNATURE):
            # The client-sent content type is not trustworthy; check the bytes.
            raise InvalidUploadError("File content is not a valid PDF.")

        upload_dir = Path(settings.upload_dir).resolve()
        upload_dir.mkdir(parents=True, exist_ok=True)

        destination = (upload_dir / safe_name).resolve()
        # Defense in depth: confirm the final path is still inside upload_dir.
        if destination.parent != upload_dir:
            raise InvalidUploadError("A valid file name is required.")

        with open(destination, "wb") as out_file:
            out_file.write(content)

        return str(destination)

    def extract_text_from_pdf(self, file_path: str) -> dict:
        """Extract text from all PDF pages and persist a processed text file."""
        source_path = Path(file_path)
        reader = PdfReader(file_path)
        pages = len(reader.pages)

        extracted_pages = []
        for page in reader.pages:
            text = (page.extract_text() or "").replace(PAGE_END, "\n")
            extracted_pages.append(text)

        full_text = "\n\n".join(extracted_pages).strip()
        processed_dir = Path(settings.upload_dir) / "processed"
        processed_dir.mkdir(parents=True, exist_ok=True)

        target_file = processed_dir / f"{source_path.stem}.txt"
        target_file.write_text("".join(page + PAGE_END for page in extracted_pages), encoding="utf-8")

        return {
            "filename": target_file.name,
            "pages": pages,
            "characters": len(full_text),
        }

    def list_documents(self) -> List[str]:
        """Return all stored PDF paths for the local backend."""
        upload_dir = Path(settings.upload_dir)
        if not upload_dir.exists():
            return []
        return [str(path) for path in upload_dir.iterdir() if path.suffix.lower() == ".pdf"]

    def has_documents(self) -> bool:
        """Check whether any documents have been uploaded."""
        return len(self.list_documents()) > 0
