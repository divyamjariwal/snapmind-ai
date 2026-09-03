import json
import shutil
from pathlib import Path

from backend.vectordb.chroma_manager import ChromaManager


class IndexingService:

    def __init__(self):

        self.metadata_dir = Path("data/metadata")

        self.chroma = ChromaManager()

    def index_single(self, metadata_file):

        with open(
            metadata_file,
            "r",
            encoding="utf-8",
        ) as f:

            data = json.load(f)

        self.chroma.add_document(
            text=data["semantic_representation"],
            metadata=data,
            document_id=Path(metadata_file).stem,
        )

    def index_all(self):
        """
        Rebuild the vector index from every metadata file
        currently stored in data/metadata/.
        """

        # Start from a clean vector store
        shutil.rmtree("data/chroma_db", ignore_errors=True)

        self.chroma = ChromaManager()

        metadata_files = sorted(self.metadata_dir.glob("*.json"))

        for index, metadata_file in enumerate(metadata_files, start=1):

            self.index_single(metadata_file)

            print(f"  [{index}/{len(metadata_files)}] Indexed {metadata_file.stem}")

        return len(metadata_files)