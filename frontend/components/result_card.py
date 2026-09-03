import streamlit as st
from pathlib import Path


class ResultCard:
    """
    Displays a professional search result card.
    """

    @staticmethod
    def render(result):

        st.container(border=True)

        image_col, info_col = st.columns([1, 2])

        with image_col:

            image_path = Path(result["image_path"])

            if image_path.exists():

                st.image(
                    str(image_path),
                    use_container_width=True,
                )

            else:

                st.warning("Screenshot file not found.")

        with info_col:

            st.subheader(result["summary"])

            # -----------------------------
            # Basic Information
            # -----------------------------

            col1, col2, col3 = st.columns(3)

            with col1:
                st.caption("Category")
                st.info(result["category"])

            with col2:
                st.caption("Document Type")
                st.write(result["document_type"])

            with col3:
                st.caption("Importance")
                st.metric(
                    label="Score",
                    value=f'{result["importance"]}/10'
                )

            st.divider()

            # -----------------------------
            # Explainable Retrieval Module
            # -----------------------------

            st.markdown("### 🎯 Retrieval Explanation")

            exp1, exp2, exp3 = st.columns(3)

            with exp1:
                st.metric(
                    "Similarity",
                    f'{result["similarity"]}%'
                )

            with exp2:
                st.metric(
                    "Confidence",
                    f'{result["confidence"]}%'
                )

            with exp3:
                st.metric(
                    "LLM Rerank",
                    f'{result["rerank_score"]}/100'
                )

            st.markdown("**Matched Fields**")

            st.success(
                "✓ Topic\n"
                "✓ Keywords\n"
                "✓ Summary"
            )

            st.info(
                "Retrieved because the query is semantically similar "
                "to the screenshot topic, keywords and summary."
            )

            st.divider()

            # -----------------------------
            # Tags
            # -----------------------------

            st.caption("Tags")

            if result["tags"]:

                badges = " • ".join(result["tags"])

                st.markdown(
                    f"**{badges}**"
                )

            # -----------------------------
            # Details
            # -----------------------------

            with st.expander("📄 OCR Text"):

                st.write(result["ocr_text"])

            with st.expander("🖼 Image Caption"):

                st.write(result["image_caption"])

        st.markdown("<br>", unsafe_allow_html=True)