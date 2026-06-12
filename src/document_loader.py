from pypdf import PdfReader


class DocumentLoader:

    def load_pdf(self, pdf_path):
        """
        Reads a PDF file and extracts all text.
        """

        reader = PdfReader(pdf_path)

        text = ""

        for page in reader.pages:

            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

        return text