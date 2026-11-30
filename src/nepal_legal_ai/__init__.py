"""Nepal Legal AI Assistant — agentic legal information assistant for Nepal.

This is a legal *information* system, not a lawyer. Nothing it produces is legal advice.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("nepal-legal-ai")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0+local"
