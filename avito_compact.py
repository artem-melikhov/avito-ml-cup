"""Gather the embeddings for a sample in disk order before random per-feed lookups."""

import numpy as np
import pyarrow as pa


class CompactEmbeddings:
    """Expose the original row IDs while holding just the rows needed by a sample."""

    def __init__(self, row_ids, vectors, original_shape):
        self.row_ids = row_ids
        self.vectors = vectors
        self.shape = original_shape
        self.dtype = vectors.dtype
        self.row_ids.flags.writeable = False
        self.vectors.flags.writeable = False

    def __getitem__(self, indices):
        indices = np.asarray(indices)
        positions = np.searchsorted(self.row_ids, indices.astype(self.row_ids.dtype, copy=False))
        if np.any(positions >= len(self.row_ids)) or np.any(self.row_ids[positions] != indices):
            raise IndexError("Embedding ID was not included in the sampled feeds")
        return self.vectors[positions]


def compact_embeddings(source, tables, *, max_bytes=2 * 1024**3):
    """Read candidate/history rows for the supplied feeds. No extra disk files.

    Use exactly the same sampled feeds for preparation and model features.
    The original mapping is returned when the compact representation exceeds
    max_bytes. The source must be the original C-order, split-local matrix.
    """
    nrows, width = source.shape
    if not nrows or not source.flags.c_contiguous:
        raise ValueError("Expected a nonempty C-contiguous embedding table")
    needed = np.zeros(nrows, dtype=bool)
    # The feature pipelines gather row zero and subsequently mask missing (-1) IDs.
    needed[0] = True
    for table in tables:
        columns = ["item_id__embedding_idx"]
        if "history__item_id__embedding_idx" in table.column_names:
            columns.append("history__item_id__embedding_idx")
        for name in columns:
            column = table[name]
            chunks = column.chunks if isinstance(column, pa.ChunkedArray) else [column]
            for chunk in chunks:
                ids = chunk.flatten().to_numpy(zero_copy_only=False)
                if not len(ids):
                    continue
                if ids.min() < -1 or ids.max() >= nrows:
                    raise IndexError(f"Out-of-range embedding ID in {name}")
                needed[np.maximum(ids, 0)] = True

    count = np.count_nonzero(needed)
    row_bytes = width * source.dtype.itemsize
    id_dtype = np.int32 if nrows <= np.iinfo(np.int32).max else np.int64
    if count * (row_bytes + np.dtype(id_dtype).itemsize) > max_bytes:
        return source
    row_ids = np.flatnonzero(needed).astype(id_dtype, copy=False)
    del needed
    vectors = np.empty((count, width), dtype=source.dtype)
    block_rows = max(1, 8 * 1024**2 // row_bytes)
    # Several million random lookups can touch virtually all 10 GB of source
    # pages. Read consecutive spans once, keeping only requested vectors in RAM.
    stream = open(source.filename, "rb", buffering=0) if isinstance(source, np.memmap) else None
    scratch = np.empty((block_rows, width), dtype=source.dtype) if stream else None
    try:
        edges = np.arange(0, nrows, block_rows, dtype=id_dtype)
        boundaries = np.r_[np.searchsorted(row_ids, edges), len(row_ids)]
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            if left == right:
                continue
            selected = row_ids[left:right]
            start, stop = int(selected[0]), int(selected[-1]) + 1
            if stream is None:
                block = source[start:stop]
            else:
                block = scratch[:stop-start]
                stream.seek(source.offset + start * row_bytes)
                if stream.readinto(block) != block.nbytes:
                    raise OSError("Incomplete read from the source embedding matrix")
            vectors[left:right] = block[selected - start]
    finally:
        if stream:
            stream.close()
    return CompactEmbeddings(row_ids, vectors, source.shape)
