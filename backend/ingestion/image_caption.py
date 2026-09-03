from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration


class ImageCaptioner:
    """
    Generates a visual caption for a screenshot using BLIP.
    """

    def __init__(self):

        self.processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )

        self.model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )

    def generate(self, image_path: str) -> str:

        image = Image.open(image_path).convert("RGB")

        inputs = self.processor(
            image,
            return_tensors="pt"
        )

        output = self.model.generate(
            **inputs,
            max_new_tokens=40
        )

        caption = self.processor.decode(
            output[0],
            skip_special_tokens=True
        )

        return caption