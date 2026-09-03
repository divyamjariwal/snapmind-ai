from pathlib import Path
import streamlit as st


class CSSLoader:

    @staticmethod
    def load():

        css_path = Path("frontend/styles/style.css")

        with open(css_path) as f:

            st.markdown(
                f"<style>{f.read()}</style>",
                unsafe_allow_html=True,
            )