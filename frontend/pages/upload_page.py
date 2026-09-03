import streamlit as st

from backend.services.upload_service import UploadService


class UploadPage:

    def render(self):

        st.markdown(
            """
            ### 📤 Upload Screenshot

            Upload any screenshot and let **SnapMind AI**
            extract text, understand the image and make it searchable.

            Supported formats:
            **PNG • JPG • JPEG • WEBP**
            """
        )

        uploaded_files = st.file_uploader(
            "Choose a Screenshot",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
        )

        if not uploaded_files:
            return

        service = UploadService()

        progress = st.progress(0)

        status = st.empty()

        for index, uploaded_file in enumerate(uploaded_files):

            status.write(
                f"Processing {index+1}/{len(uploaded_files)} : {uploaded_file.name}"
            )

            service.process_upload(uploaded_file)

            progress.progress((index + 1) / len(uploaded_files))

        st.success(f"✅ {len(uploaded_files)} screenshots uploaded successfully!")

        return

