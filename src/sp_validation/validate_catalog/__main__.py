"""Allow ``python -m sp_validation.validate_catalog`` invocation."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
