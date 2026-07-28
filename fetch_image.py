"""
Command-line utility to download an image from a URL and save it locally.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlopen


def download_image(url: str, destination: Path) -> Path:
    """Download an image from ``url`` and write it to ``destination``.

    The destination's parent directories are created as needed. Returns the
    resolved destination path once the download completes.
    """

    destination = destination.expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)

    with urlopen(url) as response, destination.open("wb") as outfile:
        outfile.write(response.read())

    return destination.resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="URL of the image to download")
    parser.add_argument(
        "output",
        type=Path,
        help="Path where the image will be saved (directories are created automatically)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    saved_path = download_image(args.url, args.output)
    print(f"Image saved to {saved_path}")


if __name__ == "__main__":
    main()
