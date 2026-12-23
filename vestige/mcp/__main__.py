"""Allow ``python -m vestige.mcp`` as an alternative to the ``vestige-mcp`` script."""

from vestige.mcp.server import main

if __name__ == "__main__":
    main()
