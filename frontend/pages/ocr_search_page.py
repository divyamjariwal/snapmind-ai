import streamlit as st

from frontend.components.ocr_search_panel import OCRSearchPanel


class OCRSearchPage:

    def render(self):

        OCRSearchPanel().render()