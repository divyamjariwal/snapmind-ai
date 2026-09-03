import streamlit as st
from pathlib import Path
import json
from collections import Counter
import plotly.express as px

class Dashboard:

    @staticmethod
    def render():

        metadata_dir = Path("data/metadata")

        files = list(metadata_dir.glob("*.json"))

        total = len(files)

        categories = set()

        category_counter = Counter()

        confidence_sum = 0

        importance_sum = 0

        for file in files:

            with open(file, "r", encoding="utf-8") as f:

                data = json.load(f)

            categories.add(data["category"])

            category_counter[data["category"]] += 1

            confidence_sum += data["confidence"]

            importance_sum += data["importance"]

        avg_confidence = (
            confidence_sum / total if total else 0
        )

        avg_importance = (
            importance_sum / total if total else 0
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric(
                "📸 Screenshots",
                total,
            )

        with c2:
            st.metric(
                "📂 Categories",
                len(categories),
            )

        with c3:
            st.metric(
                "🎯 Avg Confidence",
                f"{avg_confidence:.1f}%"
            )

        with c4:
            st.metric(
                "⭐ Avg Importance",
                f"{avg_importance:.1f}/10"
            )
        
        st.divider()

        st.subheader("📊 Category Distribution")

        chart_data = {
            "Category": list(category_counter.keys()),
            "Count": list(category_counter.values()),
        }

        fig = px.bar(
            chart_data,
            x="Category",
            y="Count",
            text="Count",
        )

        fig.update_layout(
            height=350,
            margin=dict(l=20, r=20, t=20, b=20),
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )