"""Check the larger reference graph using the installed MCP client and server."""
import argparse
from pathlib import Path

import anyio

from fibernet_mcp.doctor import check

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "voronoi_4340.json"
FIXTURE_SHA = "fb40544438cd4e7ca9bc60d8f10c6363c169b0aa7ce99f4e0a3d45b64629c584"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    anyio.run(check, FIXTURE.resolve(strict=True), FIXTURE_SHA, (4340, 5073))
