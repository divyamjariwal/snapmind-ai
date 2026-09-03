import streamlit as st

from frontend.components.result_card import ResultCard


class SearchPanel:
    """
    Generic Search Panel
    """

    def __init__(
        self,
        search_service,
        title,
        button_key,
        input_key,
    ):

        self.search_service = search_service

        self.title = title

        self.button_key = button_key

        self.input_key = input_key

    def render(self):

        st.header(self.title)

        query = st.text_input(
            "Enter your search query",
            key=self.input_key,
            placeholder="Example: CNN Notes, GATE Score, Docker Error...",
        )

        if st.button(
            "Search",
            key=self.button_key,
        ):

            if not query.strip():

                st.warning("Please enter a search query.")

                return

            with st.spinner("Searching..."):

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

                st.info("No matching screenshots found.")

                return

            st.success(
                f"Found {len(results)} result(s) in {search_time:.3f} sec."
            )

            for result in results:

                ResultCard.render(result)