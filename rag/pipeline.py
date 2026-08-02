from __future__ import annotations

import sys

from pipeline import main as project_pipeline_main


def main(argv: list[str] | None = None) -> None:
    """Run only the RAG stages using the shared project pipeline output."""
    args = list(sys.argv[1:] if argv is None else argv)
    project_pipeline_main(["--rag-only", *args])


if __name__ == "__main__":
    main()