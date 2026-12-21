from io import BytesIO
from PyPDF2 import PdfReader


def extract_text_from_pdf(pdf_file) -> str:
    """
    Extract text from an uploaded PDF resume.

    Args:
        pdf_file: Uploaded PDF file or PDF bytes.

    Returns:
        Extracted and cleaned text.

    Raises:
        ValueError: If the PDF is invalid, encrypted, or contains no text.
    """
    try:
        if isinstance(pdf_file, bytes):
            pdf_file = BytesIO(pdf_file)

        reader = PdfReader(pdf_file)

        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported.")

        pages = []

        for page in reader.pages:
            text = page.extract_text() or ""
            if text.strip():
                pages.append(text)

        extracted_text = "\n".join(pages).strip()

        if not extracted_text:
            raise ValueError(
                "No readable text found. The PDF may be scanned."
            )

        return extracted_text

    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not process PDF: {exc}") from exc

