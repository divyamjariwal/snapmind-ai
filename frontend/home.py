from pathlib import Path

import streamlit as st


from frontend.components.dashboard import Dashboard
from frontend.components.comparison_table import ComparisonTable
from frontend.components.evaluation_dashboard import EvaluationDashboard
from frontend.components.css_loader import CSSLoader
from frontend.components.hero import Hero

from frontend.pages.upload_page import UploadPage
from frontend.pages.ocr_search_page import OCRSearchPage
from frontend.pages.semantic_search_page import SemanticSearchPage
from frontend.pages.snapmind_search_page import SnapMindSearchPage


class HomePage:

    def run(self):

        st.set_page_config(
            page_title="SnapMind AI",
            page_icon="📸",
            layout="wide",
        )

        # ----------------------------------------
        # Load CSS
        # ----------------------------------------

        CSSLoader.load()

        # ----------------------------------------
        # Hero Section
        # ----------------------------------------
        
        Hero.render()

       

        # Dashboard
        Dashboard.render()


        st.divider()

        
        EvaluationDashboard.render()

        st.divider()

        # ----------------------------------------
        # Navigation Tabs
        # ----------------------------------------

        upload_tab, ocr_tab, semantic_tab, snapmind_tab = st.tabs(
            [
                "📤 Upload",
                "🔤 OCR Keyword Search",
                "🧠 Semantic Search",
                "🚀 SnapMind AI",
            ]
        )

        # ----------------------------------------
        # Upload Tab
        # ----------------------------------------

        with upload_tab:

            UploadPage().render()

    

        # ----------------------------------------
        # Search Tab
        # ----------------------------------------

        with ocr_tab:

            OCRSearchPage().render()

        with semantic_tab:

            SemanticSearchPage().render()


        with snapmind_tab:

            SnapMindSearchPage().render()
        

        st.divider()

        ComparisonTable.render()