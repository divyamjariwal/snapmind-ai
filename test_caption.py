from backend.ingestion.image_caption import ImageCaptioner

captioner = ImageCaptioner()

caption = captioner.generate(
    "data/screenshots/myimg.png"
)

print(caption)