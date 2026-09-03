from frontend.components.search_panel import SearchPanel
from backend.services.semantic_search_service import SemanticSearchService


class SemanticSearchPage:

    def render(self):

        SearchPanel(
            search_service=SemanticSearchService(),
            title="🧠 Semantic Search",
            button_key="semantic_button",
            input_key="semantic_input",
        ).render()