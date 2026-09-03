import pandas as pd
import streamlit as st
from pathlib import Path
import plotly.express as px


class EvaluationDashboard:

    @staticmethod
    def render():

        st.header("📊 Evaluation Dashboard")

        file = Path("evaluation.csv")

        if not file.exists():
            st.info("No evaluation data available.")
            return

        df = pd.read_csv(file)

        if df.empty:
            st.info("No evaluation data available.")
            return

        col1, col2 = st.columns(2)

        # ----------------------------
        # Search Time Comparison
        # ----------------------------
        with col1:

            latest = (
                df.groupby("method")
                .tail(1)
                .reset_index(drop=True)
            )

            avg_time = (
                df.groupby("method")["search_time"]
                .mean()
                .reset_index()
            )

            fig = px.bar(
                avg_time,
                x="method",
                y="search_time",
                text="search_time",
                title="Average Search Time",
            )

            fig.update_traces(
                texttemplate="%{text:.3f}s",
                textposition="outside",
            )


            fig.update_layout(height=350)

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        # ----------------------------
        # Retrieved Results
        # ----------------------------
        with col2:

            avg_results = (
                df.groupby("method")["results"]
                .mean()
                .reset_index()
            )

            fig = px.bar(
                avg_results,
                x="method",
                y="results",
                text="results",
                title="Average Retrieved Results",
            )

            fig.update_traces(
                texttemplate="%{text:.2f}",
                textposition="outside",
            )


            fig.update_layout(height=350)

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        st.divider()

        col3, col4 = st.columns(2)

        # ----------------------------
        # Method Usage
        # ----------------------------
        with col3:

            usage = (
                df["method"]
                .value_counts()
                .reset_index()
            )

            usage.columns = [
                "Method",
                "Searches",
            ]

            success = (
                df.groupby("method")["results"]
                .apply(lambda x: (x > 0).mean() * 100)
                .reset_index(name="success_rate")
            )

            fig = px.bar(
                success,
                x="method",
                y="success_rate",
                text="success_rate",
                title="Search Success Rate (%)",
            )

            fig.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside",
            )

            fig.update_layout(
                yaxis_range=[0, 100],
                height=350,
            )

            st.plotly_chart(fig, use_container_width=True)

        # ----------------------------
        # Search Time Trend
        # ----------------------------
        with col4:

            trend = df.copy()

            trend["Search No."] = range(
                1,
                len(trend) + 1,
            )

            fig = px.box(
                df,
                x="method",
                y="search_time",
                color="method",
                points="all",
                title="Search Time Distribution",
            )

            fig.update_layout(height=350)

            st.plotly_chart(fig, use_container_width=True)