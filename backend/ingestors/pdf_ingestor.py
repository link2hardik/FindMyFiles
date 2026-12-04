import pymupdf

from backend.ingestors.base_ingestor import IngestionError, BaseIngestor
from backend.ingestors.ocr_utils import ocr_bytes


class PdfIngestor(BaseIngestor):
    def __init__(self, type="pdf", accepted_formats=None, name="PDF"):
        try:
            super().__init__(type, accepted_formats, name)
        except IngestionError as e:
            raise e
        except Exception as e:
            raise IngestionError(f"Failed to initialize PdfIngestor: {str(e)}") from e

    def extract_text(self, file, use_api: bool = False):
        try:
            file.file_obj.seek(0)
            data = file.file_obj.read()
            if isinstance(data, str):
                data = data.encode("utf-8")

            with pymupdf.open(stream=data, filetype="pdf") as doc:
                page_texts = []
                for page_num, page in enumerate(doc, start=1):
                    text = page.get_text().strip()
                    if not text:
                        pix = page.get_pixmap(dpi=200)
                        text = ocr_bytes(pix.tobytes("png")).strip()
                    if text:
                        page_texts.append(f"[Page {page_num}]\n{text}")
        except IngestionError as e:
            raise e
        except Exception as e:
            raise IngestionError(
                f"PDF {file.file_name} could not be parsed: {e}"
            ) from e

        text = "\n\n".join(page_texts).strip()
        if not text:
            raise IngestionError(
                f"PDF {file.file_name} produced no text via extraction or OCR."
            )

        return text, self.extract_metadata(file)
