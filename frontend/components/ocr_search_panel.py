import streamlit as st
from pathlib import Path

from backend.services.ocr_search_service import OCRSearchService


class OCRSearchPanel:

    def __init__(self):

        self.search_service = OCRSearchService()

    def render(self):

        st.header("🔤 OCR Keyword Search")

        query = st.text_input(
            "Enter keyword",
            key="ocr_search",
            placeholder="Example: gate, docker, cnn..."
        )

        if st.button(
            "Search OCR",
            key="ocr_button"
        ):

            response = self.search_service.search(query)

            if "comparison_refresh" not in st.session_state:
                st.session_state["comparison_refresh"] = False

            if not st.session_state["comparison_refresh"]:
                st.session_state["comparison_refresh"] = True
                st.rerun()
            else:
                st.session_state["comparison_refresh"] = False

            results = response["results"]

            search_time = response["search_time"]

            if not results:

                st.warning("No matching screenshots found.")

                return

            st.success(
                f"Found {len(results)} result(s) in {search_time:.3f} sec."
            )

            for result in results:

                col1, col2 = st.columns([1, 2])

                with col1:

                    image = Path(result["image_path"])

                    if image.exists():

                        st.image(
                            str(image),
                            use_container_width=True,
                        )

                with col2:

                    st.subheader(result["summary"])

                    st.write(
                        f"**Category:** {result['category']}"
                    )

                    st.write(
                        f"**Document Type:** {result['document_type']}"
                    )

                    st.write(
                        f"**BM25 Score:** {result['similarity']}"
                    )

                    st.write(
                        f"**Tags:** {' • '.join(result['tags'])}"
                    )

                st.divider()