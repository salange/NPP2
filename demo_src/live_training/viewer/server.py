"""Backend of the live view of N++2's train_live demo.

train_live (C++) writes one line of JSON per epoch to a log file while it
trains. This server follows such files, keeps what it has read in memory and
hands it to the page in static/index.html, which draws the learning curves
with plotly and asks every second for what is new.

    uv run server.py run.jsonl                 follow one run
    uv run server.py runs/                     follow all *.jsonl of a directory, also those that appear later
    uv run server.py run.jsonl -- ../../../bin/train_live images.list --log run.jsonl
                                               start the training as well, and stop it when the server stops

Then open http://127.0.0.1:8050. Every file is one run and one colour.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import plotly
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

HERE = Path(__file__).resolve().parent
PLOTLY_JS = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"


class Follower:
    """Reads the complete new lines of the log files, again and again."""

    def __init__(self, sources: list[Path], interval: float = 0.5):
        self.sources = sources
        self.interval = interval
        self.server_id = uuid.uuid4().hex  # a page that sees another id starts from scratch
        self.events: list[dict] = []       # only grows; the page asks for everything after an index
        self.lock = threading.Lock()
        self.offsets: dict[Path, int] = {}
        self.pieces: dict[Path, bytes] = {}

    def files(self) -> list[Path]:
        found: list[Path] = []
        for source in self.sources:
            if source.is_dir():
                found.extend(sorted(source.glob("*.jsonl"), key=lambda f: (f.stat().st_mtime, f.name)))
            else:
                found.append(source)
        return found

    def read_once(self) -> None:
        for file in self.files():
            try:
                size = file.stat().st_size
            except OSError:
                continue  # not written yet
            offset = self.offsets.get(file, 0)
            new: list[dict] = []
            if size < offset:  # the file was written anew: a new run under the same name
                offset = 0
                self.pieces[file] = b""
                new.append({"run": str(file), "type": "reset"})
            if size > offset:
                with open(file, "rb") as stream:
                    stream.seek(offset)
                    data = self.pieces.get(file, b"") + stream.read(size - offset)
                lines = data.split(b"\n")
                self.pieces[file] = lines.pop()  # a line that is not finished yet waits for its rest
                for line in lines:
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(record, dict):
                        record["run"] = str(file)
                        new.append(record)
            self.offsets[file] = size
            if new:
                with self.lock:
                    self.events.extend(new)

    def run(self) -> None:
        while True:
            self.read_once()
            time.sleep(self.interval)

    def since(self, index: int) -> dict:
        with self.lock:
            index = max(0, min(index, len(self.events)))
            return {"server": self.server_id, "next": len(self.events), "events": self.events[index:]}


def create_app(follower: Follower) -> FastAPI:
    app = FastAPI(title="N++2 live training")

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(HERE / "static" / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/plotly.min.js")
    def plotly_js() -> FileResponse:  # from the plotly package: the page needs no internet
        return FileResponse(PLOTLY_JS, media_type="application/javascript")

    @app.get("/api/events")
    def events(since: int = 0) -> JSONResponse:
        return JSONResponse(follower.since(since), headers={"Cache-Control": "no-store"})

    return app


def main() -> None:
    arguments = sys.argv[1:]
    command: list[str] = []
    if "--" in arguments:
        split = arguments.index("--")
        arguments, command = arguments[:split], arguments[split + 1:]
    parser = argparse.ArgumentParser(description="Live learning curves of N++2's train_live demo.",
                                     epilog="After -- a command that is started with the server, usually train_live.")
    parser.add_argument("logs", nargs="+", type=Path, help="log files of train_live, or directories with *.jsonl files")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on (127.0.0.1: this computer only)")
    parser.add_argument("--port", type=int, default=8050)
    options = parser.parse_args(arguments)

    follower = Follower(options.logs)
    threading.Thread(target=follower.run, daemon=True).start()

    training = None
    if command:
        print("Starting:", " ".join(command), flush=True)
        training = subprocess.Popen(command)
    print(f"Learning curves at http://{options.host}:{options.port}", flush=True)
    try:
        uvicorn.run(create_app(follower), host=options.host, port=options.port, log_level="warning")
    finally:
        if training and training.poll() is None:
            training.terminate()


if __name__ == "__main__":
    main()
