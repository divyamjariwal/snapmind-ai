from frontend.components.search_panel import SearchPanel
from backend.services.snapmind_search_service import SearchService


class SnapMindSearchPage:

    def render(self):

        SearchPanel(
            search_service=SearchService(),
            title="🚀 SnapMind AI",
            button_key="snapmind_button",
            input_key="snapmind_input",
        ).render()