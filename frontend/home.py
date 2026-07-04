import streamlit as st

from backend.services.upload_service import UploadService


class HomePage:

    def run(self):

        st.set_page_config(
            page_title="SnapMind AI",
            page_icon="📸",
            layout="wide"
        )

        st.title("📸 SnapMind AI")

        st.write(
            "Upload a screenshot and let AI understand it."
        )

        uploaded_file = st.file_uploader(
            "Upload Screenshot",
            type=["png", "jpg", "jpeg", "webp"]
        )

        if uploaded_file is not None:

            service = UploadService()

            with st.spinner("Analyzing Screenshot..."):

                result = service.process_upload(uploaded_file)

            metadata = result["metadata"]

            st.success("Analysis Completed!")

            st.image(
                uploaded_file,
                caption="Uploaded Screenshot",
                use_container_width=True
            )

            st.divider()

            st.subheader("📄 OCR Text")

            st.text_area(
                "",
                result["ocr_text"],
                height=200
            )

            st.divider()

            st.subheader("🧠 AI Summary")

            st.write(metadata.summary)

            st.subheader("📂 Category")

            st.info(metadata.category)

            st.subheader("📑 Document Type")

            st.info(metadata.document_type)

            st.subheader("⭐ Importance")

            st.progress(metadata.importance / 10)

            st.write(f"{metadata.importance}/10")

            st.subheader("🏷️ Tags")

            st.write(", ".join(metadata.tags))

            st.subheader("✅ Action Items")

            if metadata.action_items:

                for item in metadata.action_items:
                    st.checkbox(item, value=False)

            else:
                st.write("No action items found.")