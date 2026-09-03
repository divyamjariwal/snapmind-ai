import streamlit as st
import pandas as pd
from pathlib import Path


class ComparisonTable:

    @staticmethod
    def render():

        file = Path("evaluation.csv")

        if not file.exists():

            st.info("No evaluation data available.")
            return

        df = pd.read_csv(file)

        if df.empty:

            st.info("No evaluation data available.")
            return

        # Keep only latest entry of each method
        latest = (
            df.groupby("method")
            .tail(1)
            .reset_index(drop=True)
        )

        # Nice ordering
        order = ["OCR", "Semantic", "SnapMind"]

        latest["method"] = pd.Categorical(
            latest["method"],
            categories=order,
            ordered=True,
        )

        latest = latest.sort_values("method")

        # Rename columns for display
        latest = latest.rename(
            columns={
                "method": "Method",
                "query": "Last Query",
                "results": "Retrieved Results",
                "search_time": "Search Time (s)",
                "retrieved_ids": "Retrieved Screenshot IDs",
            }
        )

        st.subheader("📊 Method Comparison")

        st.dataframe(
            latest,
            use_container_width=True,
            hide_index=True,
        )