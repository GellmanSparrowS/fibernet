"""Command-line launch for the optional local FiberNet MCP adapter."""
from importlib.metadata import PackageNotFoundError, version
import sys


def main():
    if sys.platform != "linux":
        raise SystemExit("FiberNet MCP currently requires Linux.")
    try:
        sdk = version("mcp")
    except PackageNotFoundError:
        raise SystemExit('Install the MCP extra with: python -m pip install "fibernet[mcp]"') from None
    if sdk != "1.29.0":
        raise SystemExit('FiberNet MCP needs MCP SDK 1.29.0; reinstall "fibernet[mcp]".')
    if sys.argv[1:] == ["doctor"]:
        from .doctor import main as launch
    else:
        from .server import main as launch
    launch()


if __name__ == "__main__":
    main()
