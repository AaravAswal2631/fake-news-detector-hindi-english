"""Start the website:  python -I -m fnd.web   then open http://127.0.0.1:8000"""

from __future__ import annotations

import argparse

import uvicorn

from fnd.web.app import create_app


def main() -> None:
    """Run the server. By default it listens on this computer only."""
    parser = argparse.ArgumentParser(description="Fake News and Misinformation Detector website")
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 only if you want other computers to reach it")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
