"""Tool definitions for function calling (OpenAI-style JSON schema)."""

from __future__ import annotations

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search the corpus. Returns the top documents for the query, each with a url, "
            "a title, keywords and a snippet that describes the whole document.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to search for."},
                    "topn": {"type": "integer", "description": "Number of results (1-50).", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open",
            "description": "Open a document by the url that search returned and read its full text.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "A url returned by search."}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find",
            "description": "Find a string inside one document and return the text around each match.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "A url returned by search."},
                    "txt": {"type": "string", "description": "The exact text to look for."},
                },
                "required": ["url", "txt"],
            },
        },
    },
]
