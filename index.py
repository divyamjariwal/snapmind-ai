from backend.services.indexing_service import IndexingService


def main():

    print("=" * 50)
    print("📚 SnapMind AI - Knowledge Base Indexing")
    print("=" * 50)

    service = IndexingService()

    service.index_all()

    print("\n✅ Indexing Completed Successfully!")


if __name__ == "__main__":
    main()