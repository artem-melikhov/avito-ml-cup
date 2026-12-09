"""Read Avito competition Parquet shards in place and cache split-local embeddings."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import struct
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


class CompetitionData:
    def __init__(self, path="competition.zip", cache_dir=".avito_cache"):
        self.path = Path(path)
        self.cache_dir = Path(cache_dir)
        with ZipFile(self.path) as archive:
            self._members = {info.filename: info for info in archive.infolist()}
        # Expose the mapping directly. Asking Arrow's mapped file to read the
        # entire buffer can prefetch the complete 19 GB archive.
        self._archive_buffer = pa.py_buffer(np.memmap(self.path, mode="r", dtype=np.uint8))

    def _stored_offset(self, member):
        header = self._archive_buffer.slice(member.header_offset, 30)
        if header[:4].to_pybytes() != b"PK\x03\x04" or member.flag_bits & 1:
            raise ValueError(f"Invalid or encrypted ZIP member: {member.filename}")
        name_size, extra_size = struct.unpack_from("<HH", header, 26)
        return member.header_offset + 30 + name_size + extra_size

    def shards(self, split):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unexpected split: {split}")
        prefix = f"competition/{split}/impressions/"
        return sorted(name for name in self._members if name.startswith(prefix) and name.endswith(".parquet"))

    def read_shard(self, shard, columns=None):
        """Decode selected columns from one shard without materializing a ZIP copy."""
        member = self._members[shard]
        if member.compress_type == ZIP_STORED:
            data = self._archive_buffer.slice(self._stored_offset(member), member.file_size)
        else:
            with ZipFile(self.path) as archive:
                data = archive.read(member)
        return pq.ParquetFile(pa.BufferReader(data)).read(columns=columns)

    def iter_shards(self, split, columns=None, shards=None):
        names = self.shards(split) if shards is None else shards
        for name in names:
            yield name, self.read_shard(name, columns=columns)

    def embeddings(self, split):
        """Return a read-only (items, 128) array; extract compressed matrices once."""
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unexpected split: {split}")
        base = f"competition/{split}/item_embeddings/"
        member = self._members[base + "data.memmap"]
        with ZipFile(self.path) as archive:
            metadata = json.loads(archive.read(base + "data.meta"))
        shape = tuple(metadata["shape"])
        if (metadata["dtype"] != "int8" or metadata["order"] != "C"
                or len(shape) != 2 or shape[1] != 128 or shape[0] * 128 != member.file_size):
            raise ValueError(f"Unexpected embedding metadata for {split}: {metadata}")
        if member.compress_type == ZIP_STORED:
            return np.memmap(self.path, dtype=np.int8, mode="r", shape=shape,
                             offset=self._stored_offset(member))

        self.cache_dir.mkdir(exist_ok=True, parents=True)
        target = self.cache_dir / f"{split}-{member.CRC:08x}.int8"
        with target.with_suffix(".lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.is_file() or target.stat().st_size != member.file_size:
                partial = target.with_suffix(".partial")
                partial.unlink(missing_ok=True)
                if shutil.disk_usage(self.cache_dir).free < member.file_size:
                    raise OSError(f"Need {member.file_size:,} free bytes in {self.cache_dir} for {split}")
                try:
                    with ZipFile(self.path) as archive, archive.open(member) as src, partial.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                    if partial.stat().st_size != member.file_size:
                        raise ValueError(f"Incomplete extraction for {split}")
                    # ZipExtFile verifies the CRC before returning the last bytes.
                    os.replace(partial, target)
                finally:
                    partial.unlink(missing_ok=True)
        return np.memmap(target, dtype=np.int8, mode="r", shape=shape)
