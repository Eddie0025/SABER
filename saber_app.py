#!/usr/bin/env python3
"""
SABER Native Desktop Application (macOS & Windows)
Runs SABER in a native OS window via pywebview with an embedded local backend.
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import webview
import app


def main():
    parser = argparse.ArgumentParser(description="Launch SABER Native Desktop App")
    parser.add_argument("--no-live", action="store_true", help="Start without auto-loading the LLM")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=840)
    args = parser.parse_args()

    server, port = app.start_embedded_server(host="127.0.0.1", port=0, live=not args.no_live)
    url = f"http://127.0.0.1:{port}"

    window = webview.create_window(
        "SABER",
        url,
        width=args.width,
        height=args.height,
        min_size=(900, 640),
        text_select=True,
    )
    app.native_window = window

    try:
        webview.start()
    finally:
        app.native_window = None
        app.shutdown_server(server)


if __name__ == "__main__":
    main()
