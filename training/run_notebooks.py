"""Execute experiment notebooks and save rendered copies with the run."""

import argparse
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from .experiment import PROFILES, atomic_write, make_run


class LoggingClient(NotebookClient):
    def process_message(self, msg, cell, cell_index):
        if msg["msg_type"] == "stream":
            print(msg["content"]["text"], end="", flush=True)
        return super().process_message(msg, cell, cell_index)


def notebook_sources(root, profile):
    notebooks = root / "notebooks"
    if profile != "research":
        return sorted(notebooks.glob("0[1-3]_*.ipynb"))
    return [*sorted((notebooks / "research").glob("0[1-3]_*.ipynb")), notebooks / "04_results.ipynb"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="debug")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--notebooks", nargs="+", choices=("01", "02", "03", "04"),
                        help="Execute selected notebooks in order.")
    parser.add_argument("--qualities", nargs="+", choices=("expert", "medium", "random"),
                        help="Research particle datasets to fit and evaluate. Defaults to all three, expert first.")
    options = parser.parse_args()
    if options.profile != "research" and (options.qualities or "04" in (options.notebooks or ())):
        parser.error("--qualities and notebook 04 require --profile research.")
    root = Path(__file__).resolve().parents[1]
    run = make_run(root, options.profile, options.seed, options.device)
    os.environ.update(SCT_PROFILE=run.name, SCT_SEED=str(run.seed), SCT_DEVICE=str(run.device))
    if options.qualities:
        os.environ["SCT_QUALITIES"] = ",".join(dict.fromkeys(options.qualities))
    sources = notebook_sources(root, run.name)
    if options.notebooks:
        sources = [source for source in sources if source.name[:2] in options.notebooks]
        missing = set(options.notebooks) - {source.name[:2] for source in sources}
        if missing:
            parser.error(f"Notebook source missing for {', '.join(sorted(missing))}.")
    for source in sources:
        if run.name == "research" and source.name.startswith("01_"):
            from .ipd_research import run_research

            seeds = tuple(range(run.seed, run.seed + 3))
            os.environ["SCT_IPD_SEEDS"] = ",".join(map(str, seeds))
            run_research(root, seeds=seeds, device=str(run.device))
        print(f"Executing {source.name}", flush=True)
        book = nbformat.read(source, as_version=4)
        for cell in book.cells:
            if cell.cell_type == "code":
                cell.outputs.clear()
                cell.execution_count = None
        destination = run.path / "notebooks" / source.name
        client = LoggingClient(book, timeout=None, resources={"metadata": {"path": str(root)}})
        try:
            client.execute()
        finally:
            atomic_write(destination, lambda path: nbformat.write(book, path))
        print(f"Saved {destination.name}", flush=True)


if __name__ == "__main__":
    main()
