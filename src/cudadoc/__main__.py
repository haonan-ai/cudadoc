"""Allow running `python3 -m cudadoc`."""

from __future__ import annotations

from cudadoc.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
