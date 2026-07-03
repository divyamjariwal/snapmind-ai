import streamlit as st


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
            st.success("Screenshot uploaded successfully!")

            st.image(
                uploaded_file,
                caption="Uploaded Screenshot",
                use_container_width=True
            )