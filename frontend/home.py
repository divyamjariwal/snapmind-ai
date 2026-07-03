import streamlit as st
from backend.ingestion.image_loader import ImageLoader
from backend.ingestion.ocr import OCRProcessor

class HomePage:
    """
    Home page of SnapMind AI.
    """

    def run(self):

        st.set_page_config(
            page_title="SnapMind AI",
            page_icon="📸",
            layout="wide"
        )

        st.title("📸 SnapMind AI")

        st.markdown(
            """
            ### Welcome to SnapMind AI

            Search your screenshots using AI.
            """
        )

        uploaded_file = st.file_uploader(
            "Upload a Screenshot",
            type=["png", "jpg", "jpeg", "webp"]
        )

        if uploaded_file is not None:

            loader = ImageLoader()

            saved_path = loader.save_image(uploaded_file)
            ocr = OCRProcessor()

            text = ocr.extract_text(saved_path)

            st.success("Screenshot uploaded successfully!")

            st.image(
                uploaded_file,
                caption="Uploaded Screenshot",
                use_container_width=True
            )

            st.info(f"Saved at: {saved_path}")
            st.subheader("Extracted Text")

            st.text_area(
                label="",
                value=text,
                height=250
            )