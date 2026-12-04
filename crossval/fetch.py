"""Downloads the dataset of a stack with several connections at once.

    fetch.py <stack file> <sequences folder> [--jobs 8]

The VOT server serves each connection at about 1-3 MB/s, so the large datasets take hours
one sequence at a time, as `vot initialize` does. This downloads the sequences in parallel,
the way this toolkit does for one (vot.dataset.common.download_dataset_meta): annotations
and channels unpacked into <sequences folder>/<name>, the metadata written last. A sequence
whose metadata has the dataset's uid is complete and is skipped, so a download resumes.
Runs with this toolkit; the exit code is 0 when every sequence is complete.
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from vot.dataset.layout import METADATA_FILE, SequenceList, write_metadata
from vot.utilities import read_properties
from vot.utilities.net import download_json, download_uncompress, get_base_url, join_url


def complete(directory: Path, sequence: dict[str, Any]) -> bool:
    """Whether a sequence is fully downloaded: its metadata carries the uid of the dataset."""
    metadata = directory / METADATA_FILE
    return metadata.is_file() and read_properties(str(metadata)).get("uid") == sequence["annotations"]["uid"]


def download_sequence(url: str, root: Path, sequence: dict[str, Any]) -> str | None:
    """Downloads one sequence; returns its name on failure."""
    directory = root / sequence["name"]
    if complete(directory, sequence):
        return None
    directory.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"name": sequence["name"], "fps": sequence["fps"], "format": "default"}
    metadata: dict[str, Any] = sequence.get("metadata") or {}
    for key, value in metadata.items():
        if not key.startswith("channels.") and key not in data:
            data[key] = value
    data["uid"] = sequence["annotations"]["uid"]
    base = get_base_url(url) + "/"
    try:
        download_uncompress(join_url(base, sequence["annotations"]["url"]), str(directory))
        for name, channel in sequence["channels"].items():
            (directory / name).mkdir(exist_ok=True)
            candidates = list(dict.fromkeys(join_url(prefix, channel["url"]) for prefix in (base, url + "/")))
            for attempt, candidate in enumerate(candidates):
                try:
                    download_uncompress(candidate, str(directory / name))
                    break
                except Exception:
                    if attempt == len(candidates) - 1:
                        raise
            data["channels." + name] = name + "/" + channel.get("pattern", "")
    except Exception as error:  # no metadata is written, so the sequence is fetched again
        print(f"failed {sequence['name']}: {error}", flush=True)
        return sequence["name"]
    write_metadata(directory, data)
    print(f"done {sequence['name']}", flush=True)
    return None


def fetch(stack: Path, root: Path, jobs: int) -> int:
    url: str = yaml.safe_load(stack.read_text())["dataset"]
    document: dict[str, Any] = download_json(url)
    sequences: list[dict[str, Any]] = document["sequences"]
    root.mkdir(parents=True, exist_ok=True)
    left = [sequence for sequence in sequences if not complete(root / sequence["name"], sequence)]
    print(f"{len(sequences)} sequences, {len(left)} to download with {jobs} connections", flush=True)
    def one(sequence: dict[str, Any]) -> str | None:
        return download_sequence(url, root, sequence)

    with ThreadPoolExecutor(jobs) as pool:
        failed = [name for name in pool.map(one, left) if name]
    SequenceList(root).write([sequence["name"] for sequence in sequences])
    if failed:
        print(f"{len(failed)} sequences failed: {', '.join(failed)}")
        return 1
    print(f"all {len(sequences)} sequences downloaded")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("stack", type=Path)
    parser.add_argument("sequences", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    arguments = parser.parse_args()
    return fetch(arguments.stack, arguments.sequences, arguments.jobs)


if __name__ == "__main__":
    sys.exit(main())
