"""Course Q&A assistant: retrieval-augmented question answering over lecture PDFs."""
from .pipeline import CourseQA, build_index
from .retrieval import CourseIndex

__all__ = ["CourseQA", "CourseIndex", "build_index"]
__version__ = "0.1.0"
