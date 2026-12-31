"""Build the knowledge base index ahead of time (run in the Docker build or a CI job).

    python -m scripts.build_index
"""

from app.config import get_settings
from app.knowledge_base import KnowledgeBase

if __name__ == "__main__":
    count = KnowledgeBase(get_settings()).build()
    print(f"Indexed {count} chunks")
