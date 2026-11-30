"""An asynchronous sector device with explicit durability boundaries."""

import os
import struct
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import BoundedSemaphore


GEOMETRY = struct.Struct('!4sII')
FRAME = struct.Struct('!4sII')
ADDRESS = struct.Struct('!I')


class DeviceError(IOError):
    pass


class DeviceBusy(RuntimeError):
    pass


class Device:
    """One owner per image. Writes and flushes are processed in submission order."""

    def __init__(self, path, *, sectors, sector_size, queue_limit=32, on_fragment=None):
        if any(type(n) is not int or not 0 < n < 2**32 for n in (sectors, sector_size, queue_limit)):
            raise ValueError('invalid geometry or queue limit')
        self._sectors, self._sector_size = sectors, sector_size
        self._on_fragment = on_fragment
        path = Path(path)
        self._image = path.open('r+b') if path.exists() else path.open('x+b')
        self._stable, self._pending = {}, {}
        self._epoch, self._failed = 0, False
        try:
            self._recover()
        except BaseException:
            self._image.close()
            raise
        self._queued = BoundedSemaphore(queue_limit)
        self._worker = ThreadPoolExecutor(max_workers=1)

    def _recover(self):
        image = self._image
        config = GEOMETRY.pack(b'BLK1', self._sectors, self._sector_size)
        if os.fstat(image.fileno()).st_size == 0:
            image.write(config)
            image.flush()
            os.fsync(image.fileno())
            return
        if image.read(len(config)) != config:
            raise DeviceError('invalid image or geometry mismatch')
        while True:
            offset = image.tell()
            header = image.read(FRAME.size)
            if not header:
                return
            if len(header) < FRAME.size:
                break
            magic, epoch, count = FRAME.unpack(header)
            if magic != b'FLSH' or epoch != self._epoch + 1 or not 0 < count <= self._sectors:
                raise DeviceError('invalid barrier header')
            blocks = {}
            chain = sha256(header)
            for _ in range(count):
                entry = image.read(ADDRESS.size + self._sector_size)
                if len(entry) != ADDRESS.size + self._sector_size:
                    break
                address = ADDRESS.unpack_from(entry)[0]
                if address >= self._sectors or address in blocks:
                    raise DeviceError('invalid address in flush frame')
                blocks[address] = entry[ADDRESS.size:]
                chain.update(entry)
            if len(blocks) != count:
                break
            digest = image.read(32)
            if len(digest) < 32:
                break
            if chain.digest() != digest:
                raise DeviceError('corrupt barrier checksum')
            self._stable.update(blocks)
            self._epoch = epoch
        image.seek(offset)
        image.truncate()
        image.flush()
        os.fsync(image.fileno())

    def _submit(self, action, *args):
        if not self._queued.acquire(blocking=False):
            raise DeviceBusy('asynchronous request queue is full')

        def run():
            try:
                return action(*args)
            finally:
                self._queued.release()

        def release_cancelled(future):
            if future.cancelled():
                self._queued.release()

        try:
            future = self._worker.submit(run)
        except BaseException:
            self._queued.release()
            raise
        future.add_done_callback(release_cancelled)
        return future

    def _check(self):
        if self._failed:
            raise DeviceError('device requires reopen after failed flush')

    def write(self, sector, body):
        if (type(sector) is not int or not 0 <= sector < self._sectors
                or not isinstance(body, bytes) or len(body) != self._sector_size):
            raise ValueError('expected one complete in-bounds sector')
        return self._submit(self._write, sector, body)

    def _write(self, sector, body):
        self._check()
        self._pending[sector] = body

    def read_committed(self, sector):
        if type(sector) is not int or not 0 <= sector < self._sectors:
            raise ValueError('sector out of bounds')
        return self._submit(self._read, sector)

    def _read(self, sector):
        self._check()
        return self._stable.get(sector, bytes(self._sector_size))

    def flush(self):
        return self._submit(self._flush)

    def _flush(self):
        self._check()
        if not self._pending:
            return self._epoch
        epoch = self._epoch + 1
        header = FRAME.pack(b'FLSH', epoch, len(self._pending))
        chain = sha256(header)
        try:
            self._image.write(header)
            for address, body in self._pending.items():
                entry = ADDRESS.pack(address) + body
                self._image.write(entry)
                chain.update(entry)
            if self._on_fragment is not None:
                self._image.flush()
                self._on_fragment(epoch)
            self._image.write(chain.digest())
            self._image.flush()
            os.fsync(self._image.fileno())
        except BaseException:
            self._failed = True
            raise
        self._epoch = epoch
        self._stable.update(self._pending)
        self._pending.clear()
        return epoch

    def close(self):
        self._worker.shutdown()
        self._image.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
