"""Root-level main wrapper - imports from package for backward compatibility"""

from meeting_minutes_agent.main import (
    _load_meta_yaml,
    main,
    run_pipeline_with_markdown,
)

__all__ = ["_load_meta_yaml", "main", "run_pipeline_with_markdown"]

if __name__ == "__main__":
    main()
