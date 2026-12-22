"""Client for the deep research corpus API.

    from renux import CorpusClient, DatasetClient, TOOLS

``CorpusClient`` gives an agent the three tools (search, open, find).
``DatasetClient`` gives an evaluation harness the benchmark questions by category.
``TOOLS`` holds the tool definitions in the JSON-schema form used for function calling.
"""

from .corpus import CorpusClient, Document, FindResult, Occurrence, SearchHit
from .datasets import Category, DatasetClient, Question
from .errors import ApiError
from .tools import TOOLS

__all__ = [
    "ApiError",
    "Category",
    "CorpusClient",
    "DatasetClient",
    "Document",
    "FindResult",
    "Occurrence",
    "Question",
    "SearchHit",
    "TOOLS",
]
__version__ = "0.1.0"
