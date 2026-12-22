"""Bounded asynchronous JSONL diagnostics; this is not a safety monitor."""
import json
import math
import os
from pathlib import Path
import queue
import threading
import time
import uuid

import numpy as np


def _copy(value):
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_copy(v) for v in value]
    return value


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class DiagnosticLog:
    """Copy snapshots and queue without waiting for file IO in the control loop.

    A queue-full or IO error is reported; a final summary contains the number
    of discarded records. A process kill or power loss can lose recent records.
    """
    def __init__(self, directory, metadata, capacity=1024, sync_interval=2.0):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / ('diagnostic_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:10] + '.jsonl')
        self.file = self.path.open('x', encoding='utf8', buffering=1)
        self.queue = queue.Queue(maxsize=capacity)
        self.stop_event = threading.Event()
        self.sync_interval = sync_interval
        self.submitted = self.written = self.dropped = 0
        self.error = None
        # Metadata is stored before any control operation is requested.
        self.file.write(json.dumps({'type': 'metadata', **_jsonable(metadata)}, allow_nan=False) + '\n')
        self.file.flush()
        self.thread = threading.Thread(target=self._run, name='rl-diagnostic-writer', daemon=True)
        self.thread.start()

    def emit(self, record):
        if self.stop_event.is_set() or self.error is not None:
            self.dropped += 1
            return False
        try:
            self.queue.put_nowait(_copy(record))
            self.submitted += 1
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _run(self):
        last_sync = time.monotonic()
        try:
            while not self.stop_event.is_set() or not self.queue.empty():
                try:
                    item = self.queue.get(timeout=.1)
                except queue.Empty:
                    item = None
                if item is not None:
                    self.file.write(json.dumps(_jsonable(item), allow_nan=False, separators=(',', ':')) + '\n')
                    self.written += 1
                if time.monotonic() - last_sync >= self.sync_interval:
                    self.file.flush()
                    os.fsync(self.file.fileno())
                    last_sync = time.monotonic()
            self.file.write(json.dumps({'type': 'log_summary', 'submitted': self.submitted,
                                        'written': self.written, 'dropped': self.dropped}) + '\n')
            self.file.flush()
            os.fsync(self.file.fileno())
        except Exception as exc:
            self.error = repr(exc)
        finally:
            self.file.close()

    def close(self, timeout=3.0):
        self.stop_event.set()
        self.thread.join(timeout)
        return not self.thread.is_alive() and self.error is None
