"""Readers for the published archive. Both zipped and extracted data work."""

import csv
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "downloads" / "PhononBench-SSCHA.zip"


class Benchmark:
    def __init__(self, path):
        self.path = Path(path)
        self.archive = None

    def __enter__(self):
        if not self.path.is_dir():
            self.archive = ZipFile(self.path)
        return self

    def __exit__(self, *args):
        if self.archive:
            self.archive.close()

    def read(self, name):
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid benchmark path")
        if self.archive:
            return self.archive.read(name)
        return (self.path / name).read_bytes()

    def rows(self):
        return list(
            csv.DictReader(StringIO(self.read("index.csv").decode("utf-8-sig")))
        )

    def arrays(self, name):
        with np.load(BytesIO(self.read(name)), allow_pickle=False) as arrays:
            return dict(arrays)
