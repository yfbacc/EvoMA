"""
Agentic Memory Package — split from the monolithic agents/agentic_memory_*.py files.

Lazily re-exports the two main public classes so external code can use:
    from agentic_memory import AgenticMemoryManager, AgenticMemoryController
"""

__all__ = [
    "AgenticMemoryManager",
    "AgenticMemoryController",
]


def __getattr__(name):
    if name == "AgenticMemoryManager":
        from .manager import AgenticMemoryManager
        return AgenticMemoryManager
    if name == "AgenticMemoryController":
        from .controller import AgenticMemoryController
        return AgenticMemoryController
    raise AttributeError(name)
