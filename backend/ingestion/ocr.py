import easyocr


class OCRProcessor:

    def __init__(self):

        self.reader = easyocr.Reader(["en"])

    def extract_text(self, image_path):

        results = self.reader.readtext(str(image_path))

        extracted_text = ""

        for result in results:
            extracted_text += result[1] + "\n"

        return extracted_text.strip()