import streamlit as st


class Hero:

    @staticmethod
    def render():

        st.markdown(
            """
            <div style="text-align:center; padding:20px 0 10px 0;">

            <h1>📸 SnapMind AI</h1>

            <h4 style="color:gray;">
            AI-powered Screenshot Knowledge Engine
            </h4>

            <p style="font-size:18px;color:#888;">
            Upload screenshots, let AI understand them,
            and search them later using natural language.
            </p>

            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()