"""An asynchronous sector device with explicit durability boundaries.

``Device`` models one local block image.  ``DeviceGroup`` owns several such
images and lets a caller commit writes on a chosen subset of members with one
durable group barrier while requests that touch no member of a stuck barrier
keep being served.
"""

import fcntl
import json
import os
import re
import struct
from concurrent.futures import Future, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import BoundedSemaphore, Condition, Lock


GEOMETRY = struct.Struct('!4sII')
FRAME = struct.Struct('!4sII')
ADDRESS = struct.Struct('!I')
TRAILER = struct.Struct('!4sI32s')

_MAX_MEMBERS = 8
_MAX_STAGED = 32
_MAX_READ_BATCH = 32
_LOG_MAGIC = b'GLOG'
_GROUP_MAGIC = b'GRP1'
_NAME_RE = re.compile(r'[A-Za-z0-9_-]{1,32}\Z')
_LOG_COMPACT_BYTES = 32 * 1024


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


def _fsync_dir(path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _recover_blk1_prefix(image, sectors, sector_size):
    """Validate the legacy BLK1/FLSH prefix.

    Returns the stable blocks, the legacy epoch, and the offset just past the
    last complete frame.  Incomplete terminal frames are truncated; complete
    frames that fail validation raise ``DeviceError``.
    """
    config = GEOMETRY.pack(b'BLK1', sectors, sector_size)
    size = os.fstat(image.fileno()).st_size
    if size == 0:
        image.write(config)
        image.flush()
        os.fsync(image.fileno())
        return {}, 0, len(config)
    if image.read(len(config)) != config:
        raise DeviceError('invalid image or geometry mismatch')
    stable, epoch = {}, 0
    while True:
        offset = image.tell()
        header = image.read(FRAME.size)
        if not header:
            return stable, epoch, offset
        if len(header) < FRAME.size:
            break
        magic, frame_epoch, count = FRAME.unpack(header)
        if magic == _GROUP_MAGIC:
            # The legacy BLK1/FLSH prefix ends here; group frames follow.
            image.seek(offset)
            return stable, epoch, offset
        if magic != b'FLSH' or frame_epoch != epoch + 1 or not 0 < count <= sectors:
            raise DeviceError('invalid barrier header')
        blocks = {}
        chain = sha256(header)
        for _ in range(count):
            entry = image.read(ADDRESS.size + sector_size)
            if len(entry) != ADDRESS.size + sector_size:
                break
            address = ADDRESS.unpack_from(entry)[0]
            if address >= sectors or address in blocks:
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
        stable.update(blocks)
        epoch = frame_epoch
    image.seek(offset)
    image.truncate()
    image.flush()
    os.fsync(image.fileno())
    return stable, epoch, offset


class _Record:
    __slots__ = ('id', 'members', 'state', 'slot_released', 'min_ids')

    QUEUED = 'queued'
    RUNNING = 'running'
    CANCELLED = 'cancelled'
    DONE = 'done'

    def __init__(self, request_id, members):
        self.id = request_id
        self.members = members
        self.state = self.QUEUED
        self.slot_released = False
        # Per-member id of the request this one must follow.
        self.min_ids = {}


class DeviceGroup:
    """Several block images joined by one durable group barrier.

    Requests are accepted into a bounded queue and run on a thread pool.  A
    request only waits for earlier accepted requests whose member sets
    intersect its own; disjoint requests run in parallel.  A successful group
    barrier is durable for every selected member before any caller sees it.
    """

    def __init__(self, members, *, state_dir, sectors, sector_size,
                 queue_limit=32, on_checkpoint=None):
        if not isinstance(members, dict) or not 1 <= len(members) <= _MAX_MEMBERS:
            raise ValueError('members must be a mapping of 1 to 8 names')
        names, paths = [], []
        for name, raw_path in members.items():
            if not isinstance(name, str) or _NAME_RE.fullmatch(name) is None:
                raise ValueError('invalid member name')
            if not isinstance(raw_path, (str, Path)) or not str(raw_path):
                raise ValueError('invalid member path')
            path = Path(raw_path)
            names.append(name)
            paths.append(path)
        if len(set(paths)) != len(paths) or len(set(names)) != len(names):
            raise ValueError('member names and paths must be distinct')
        if type(sectors) is not int or not 1 <= sectors <= 65536:
            raise ValueError('sectors out of range')
        if type(sector_size) is not int or not 1 <= sector_size <= 4096:
            raise ValueError('sector_size out of range')
        if type(queue_limit) is not int or not 1 <= queue_limit <= 64:
            raise ValueError('queue_limit out of range')
        if on_checkpoint is not None and not callable(on_checkpoint):
            raise ValueError('on_checkpoint must be callable')

        self._names = tuple(sorted(names))
        self._paths = {name: Path(members[name]) for name in names}
        self._state_dir = Path(state_dir)
        self._sectors = sectors
        self._sector_size = sector_size
        self._queue_limit = queue_limit
        self._on_checkpoint = on_checkpoint
        self._closed = False
        self._closing = False

        self._lock = Lock()
        self._cond = Condition(self._lock)
        self._slots = BoundedSemaphore(queue_limit)
        self._active = []
        # Per-member submission-order watermarks: every request touching a
        # member runs after every earlier accepted request touching that
        # member, including requests already executing.  Ids (not record
        # references) are stored so finished records can be reclaimed.
        self._member_accepted = {name: -1 for name in self._names}
        self._member_completed = {name: -1 for name in self._names}
        self._next_id = 0
        self._failed = set()
        self._pending = {name: {} for name in self._names}
        self._stable = {name: {} for name in self._names}
        self._epoch = {name: 0 for name in self._names}
        self._files = {}
        self._prefix_len = {}
        self._prefix_epoch = {}
        self._offset = {}
        self._log_seq = 0
        self._log_prev = b'\x00' * 32
        self._log_file = None

        self._state_dir.mkdir(parents=True, exist_ok=True)
        if not self._state_dir.is_dir():
            raise ValueError('state_dir is not a directory')
        self._lock_fd = os.open(str(self._state_dir / 'group.lock'),
                                os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(self._lock_fd)
            raise DeviceError('group state directory is already in use')
        self._executor = ThreadPoolExecutor(max_workers=queue_limit)
        try:
            self._open_members()
            self._open_state()
            self._recover()
        except BaseException:
            self._executor.shutdown(wait=False)
            self._shutdown_files()
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            os.close(self._lock_fd)
            raise

    # ------------------------------------------------------------------ open

    def _open_members(self):
        for name in self._names:
            path = self._paths[name]
            path.parent.mkdir(parents=True, exist_ok=True)
            image = path.open('r+b') if path.exists() else path.open('x+b')
            try:
                fcntl.flock(image.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                image.close()
                raise DeviceError(f'member {name} is already in use')
            self._files[name] = image

    def _open_state(self):
        config_path = self._state_dir / 'group.json'
        payload = {
            'version': 1,
            'members': [[name, str(self._paths[name])] for name in self._names],
            'sectors': self._sectors,
            'sector_size': self._sector_size,
        }
        encoded = json.dumps(payload, sort_keys=True).encode('utf-8')
        if config_path.exists():
            try:
                existing = json.loads(config_path.read_text('utf-8'))
            except (OSError, ValueError) as exc:
                raise DeviceError('group state is unreadable') from exc
            if existing != payload:
                raise DeviceError('group configuration does not match stored state')
        else:
            self._atomic_write_state(config_path, encoded)
        log_path = self._state_dir / 'group.log'
        self._log_file = log_path.open('r+b') if log_path.exists() else log_path.open('x+b')

    def _atomic_write_state(self, path, body):
        tmp = path.with_name(path.name + '.tmp')
        with tmp.open('w+b') as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)

    # -------------------------------------------------------------- recovery

    def _recover(self):
        prepared = {}
        for name in self._names:
            image = self._files[name]
            image.seek(0)
            stable, blk_epoch, prefix_end = _recover_blk1_prefix(
                image, self._sectors, self._sector_size)
            self._stable[name] = stable
            self._prefix_len[name] = prefix_end
            self._prefix_epoch[name] = blk_epoch
            trailer_epoch, prepared[name] = self._recover_group_tail(
                name, image, prefix_end, blk_epoch)
            self._epoch[name] = trailer_epoch if trailer_epoch else blk_epoch
            self._offset[name] = image.tell()
        decided = self._recover_log()
        if self._log_seq == 0:
            # First open of a group over pre-existing BLK1 images (or a fresh
            # group): seed the decision log with the epochs already durable in
            # the images so later decisions chain from a complete record.
            decided = self._bootstrap_log()
        for name in self._names:
            expected = decided.get(name, 0)
            current = self._epoch[name]
            if expected == current:
                if prepared[name] is not None:
                    self._discard_prepare(name, prepared[name][3])
                continue
            if expected > current and prepared[name] is not None:
                frame_epoch, blocks, digest, start = prepared[name]
                if frame_epoch == expected:
                    # The durable decision exists even though the trailer was
                    # never written: seal it so later appends stay recoverable.
                    self._stable[name].update(blocks)
                    self._epoch[name] = frame_epoch
                    image = self._files[name]
                    end = (start + FRAME.size
                           + len(blocks) * (ADDRESS.size + self._sector_size) + 32)
                    image.seek(end)
                    image.write(TRAILER.pack(_GROUP_MAGIC, frame_epoch, digest))
                    image.flush()
                    os.fsync(image.fileno())
                    self._offset[name] = end + TRAILER.size
                    continue
            raise DeviceError(
                f'member {name} durable state does not match group decision log')

    def _discard_prepare(self, name, frame_start):
        image = self._files[name]
        image.seek(frame_start)
        image.truncate()
        image.flush()
        os.fsync(image.fileno())
        image.seek(frame_start)
        self._offset[name] = frame_start

    def _recover_group_tail(self, name, image, offset, blk_epoch):
        """Parse GRP1 prepare frame + decision trailer past the BLK1 prefix.

        Returns ``(decided_epoch, prepared)`` where ``prepared`` is either
        ``None`` or ``(epoch, blocks, digest, frame_start)`` describing a
        complete but undecided prepare frame.

        A sealed GRP1 frame is usually an incremental frame at the next
        epoch, but it may be a full-state snapshot written by compaction whose
        epoch jumps ahead.  A snapshot replaces the reconstructed blocks; an
        incremental frame must use exactly the next epoch.
        """
        trailer_epoch = 0
        prepared = None
        frame_start = offset
        while True:
            frame_start = image.tell()
            header = image.read(FRAME.size)
            if not header:
                return trailer_epoch, prepared
            if len(header) < FRAME.size:
                break
            magic, epoch, count = FRAME.unpack(header)
            is_snapshot = epoch > blk_epoch + 1
            if magic != _GROUP_MAGIC or epoch <= blk_epoch or not 0 < count <= self._sectors:
                raise DeviceError('invalid group barrier header')
            blocks = {}
            chain = sha256(header)
            for _ in range(count):
                entry = image.read(ADDRESS.size + self._sector_size)
                if len(entry) != ADDRESS.size + self._sector_size:
                    break
                address = ADDRESS.unpack_from(entry)[0]
                if address >= self._sectors or address in blocks:
                    raise DeviceError('invalid address in group frame')
                blocks[address] = entry[ADDRESS.size:]
                chain.update(entry)
            if len(blocks) != count:
                break
            digest = image.read(32)
            if len(digest) < 32:
                break
            frame_digest = chain.digest()
            if frame_digest != digest:
                raise DeviceError('corrupt group barrier checksum')
            trailer = image.read(TRAILER.size)
            if len(trailer) == 0:
                # Fully prepared, not yet decided: keep it until the decision
                # log has been reconciled.
                return trailer_epoch, (epoch, blocks, frame_digest, frame_start)
            if len(trailer) < TRAILER.size:
                break
            t_magic, t_epoch, t_digest = TRAILER.unpack(trailer)
            if t_magic != _GROUP_MAGIC or t_epoch != epoch or t_digest != frame_digest:
                raise DeviceError('invalid group barrier trailer')
            if is_snapshot:
                # Full-state snapshot: replace everything reconstructed so far.
                self._stable[name] = dict(blocks)
            else:
                self._stable[name].update(blocks)
            blk_epoch = epoch
            trailer_epoch = epoch
            prepared = None
            # Do not probe for trailing bytes here: reading would consume the
            # first byte of the next frame's header.  The loop's own header
            # read handles the end of file on the next iteration.
            continue
        # An incomplete prepare frame is an interrupted attempt: drop it.
        image.seek(frame_start)
        image.truncate()
        image.flush()
        os.fsync(image.fileno())
        image.seek(frame_start)
        return trailer_epoch, prepared

    def _bootstrap_log(self):
        epochs = [self._epoch[name] for name in self._names]
        epoch_bytes = struct.pack('!%dI' % len(self._names), *epochs)
        header = FRAME.pack(_LOG_MAGIC, 1, len(self._names))
        digest = sha256(b'\x00' * 32 + header + epoch_bytes).digest()
        log = self._log_file
        log.seek(0)
        log.truncate()
        log.write(header + epoch_bytes + digest)
        log.flush()
        os.fsync(log.fileno())
        _fsync_dir(self._state_dir)
        self._log_seq = 1
        self._log_prev = digest
        return dict(zip(self._names, epochs))

    def _recover_log(self):
        log = self._log_file
        log.seek(0)
        decided = {name: 0 for name in self._names}
        prev = b'\x00' * 32
        seq = 0
        while True:
            start = log.tell()
            header = log.read(FRAME.size)
            if not header:
                self._log_prev = prev
                self._log_seq = seq
                return decided
            if len(header) < FRAME.size:
                break
            magic, entry_seq, count = FRAME.unpack(header)
            if magic != _LOG_MAGIC or entry_seq != seq + 1 or count != len(self._names):
                raise DeviceError('invalid group decision log header')
            epoch_bytes = log.read(count * 4)
            if len(epoch_bytes) < count * 4:
                break
            digest = log.read(32)
            if len(digest) < 32:
                break
            chain = sha256(prev + header + epoch_bytes)
            if chain.digest() != digest:
                raise DeviceError('corrupt group decision log')
            epochs = struct.unpack('!%dI' % count, epoch_bytes)
            for name, epoch in zip(self._names, epochs):
                decided[name] = epoch
            prev = digest
            seq = entry_seq
        log.seek(start)
        log.truncate()
        log.flush()
        os.fsync(log.fileno())
        self._log_prev = prev
        self._log_seq = seq
        return decided

    # ------------------------------------------------------------- scheduling

    def _accept(self, members, fn, *args):
        with self._lock:
            if self._closing or self._closed:
                raise DeviceError('group is closing')
            member_set = frozenset(members)
            if member_set & self._failed:
                future = Future()
                future.set_exception(
                    DeviceError('member requires reopen after failed barrier'))
                return future
        if not self._slots.acquire(blocking=False):
            raise DeviceBusy('asynchronous request queue is full')
        future = Future()
        with self._lock:
            record = _Record(self._next_id, member_set)
            self._next_id += 1
            self._active.append(record)
            for name in member_set:
                record.min_ids[name] = self._member_accepted[name]
                self._member_accepted[name] = record.id

        def cancel():
            with self._cond:
                if record.state != _Record.QUEUED:
                    return False
                record.state = _Record.CANCELLED
                ok = Future.cancel(future)
                if ok and not record.slot_released:
                    record.slot_released = True
                    self._slots.release()
                self._cond.notify_all()
            return ok

        future.cancel = cancel

        def worker():
            try:
                with self._cond:
                    while True:
                        if record.state == _Record.CANCELLED:
                            return
                        if record.members & self._failed:
                            record.state = _Record.DONE
                            self._cond.notify_all()
                            if not future.cancelled():
                                future.set_exception(DeviceError(
                                    'member requires reopen after failed barrier'))
                            return
                        if self._runnable(record):
                            if not future.set_running_or_notify_cancel():
                                record.state = _Record.CANCELLED
                                self._cond.notify_all()
                                return
                            record.state = _Record.RUNNING
                            break
                        self._cond.wait()
                try:
                    result = fn(*args)
                except (DeviceError, DeviceBusy):
                    raise
                except OSError as exc:
                    raise DeviceError(str(exc)) from exc
                if not future.cancelled():
                    future.set_result(result)
            except BaseException as exc:
                if not future.done():
                    if isinstance(exc, (DeviceError, DeviceBusy)):
                        future.set_exception(exc)
                    else:
                        future.set_exception(DeviceError(str(exc)))
            finally:
                with self._cond:
                    if record.state != _Record.CANCELLED:
                        record.state = _Record.DONE
                    for name in record.members:
                        self._member_completed[name] = max(
                            self._member_completed[name], record.id)
                    self._active = [r for r in self._active if r is not record]
                    self._cond.notify_all()
                if not record.slot_released:
                    record.slot_released = True
                    self._slots.release()

        try:
            self._executor.submit(worker)
        except BaseException:
            with self._lock:
                self._active = [r for r in self._active if r is not record]
                for name in member_set:
                    if self._member_accepted.get(name) == record.id:
                        self._member_accepted[name] = record.min_ids.get(name, -1)
            if not record.slot_released:
                self._slots.release()
            raise
        return future

    def _runnable(self, record):
        for name, min_id in record.min_ids.items():
            if self._member_completed[name] < min_id:
                return False
        return True

    # ---------------------------------------------------------------- public

    def _check_member(self, member):
        if not isinstance(member, str) or member not in self._epoch:
            raise ValueError('unknown member')

    def write(self, member, sector, body):
        self._check_member(member)
        if type(sector) is not int or not 0 <= sector < self._sectors:
            raise ValueError('sector out of bounds')
        if not isinstance(body, bytes) or len(body) != self._sector_size:
            raise ValueError('expected one complete in-bounds sector')
        return self._accept((member,), self._do_write, member, sector, body)

    def _do_write(self, member, sector, body):
        with self._lock:
            if member in self._failed:
                raise DeviceError('member requires reopen after failed barrier')
            staged = self._pending[member]
            if sector not in staged and len(staged) >= _MAX_STAGED:
                raise DeviceBusy('member has 32 staged sectors')
            staged[sector] = body
        return None

    def read_committed(self, member, sector):
        self._check_member(member)
        if type(sector) is not int or not 0 <= sector < self._sectors:
            raise ValueError('sector out of bounds')
        return self._accept((member,), self._do_read_one, member, sector)

    def read_many(self, requests):
        if not isinstance(requests, (list, tuple)) or not 1 <= len(requests) <= _MAX_READ_BATCH:
            raise ValueError('expected 1 to 32 (member, sector) requests')
        normalized = []
        members = set()
        for item in requests:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError('each request must be a (member, sector) pair')
            member, sector = item
            self._check_member(member)
            if type(sector) is not int or not 0 <= sector < self._sectors:
                raise ValueError('sector out of bounds')
            normalized.append((member, sector))
            members.add(member)
        return self._accept(members, self._do_read, tuple(normalized))

    def _do_read_one(self, member, sector):
        return self._do_read(((member, sector),))[0]

    def _do_read(self, requests):
        with self._lock:
            if set(member for member, _ in requests) & self._failed:
                raise DeviceError('member requires reopen after failed barrier')
            return tuple(self._stable[member].get(sector, bytes(self._sector_size))
                         for member, sector in requests)

    def flush(self, names):
        if not isinstance(names, (list, tuple)) or not 1 <= len(names) <= _MAX_MEMBERS:
            raise ValueError('expected 1 to 8 member names')
        if len(set(names)) != len(names):
            raise ValueError('duplicate member in barrier')
        for name in names:
            self._check_member(name)
        ordered = tuple(sorted(names))
        return self._accept(ordered, self._do_flush, ordered)

    def _do_flush(self, names):
        with self._lock:
            if set(names) & self._failed:
                raise DeviceError('member requires reopen after failed barrier')
            snapshots = {}
            for name in names:
                if self._pending[name]:
                    snapshots[name] = dict(self._pending[name])
                    self._pending[name].clear()
        if not snapshots:
            with self._lock:
                return {name: self._epoch[name] for name in names}
        changed = tuple(sorted(snapshots))
        try:
            prepared_digests = self._prepare(changed, snapshots)
            if self._on_checkpoint is not None:
                self._on_checkpoint('after_prepare', changed)
            # The log entry makes the decision durable; advancing the in-memory
            # epochs under the same lock keeps disjoint concurrent barriers
            # from recording a stale epoch vector.
            self._decide(changed)
            if self._on_checkpoint is not None:
                self._on_checkpoint('after_decision', changed)
            self._commit_trailers(changed, prepared_digests)
        except BaseException:
            self._mark_failed(names)
            raise
        with self._lock:
            for name in changed:
                self._stable[name].update(snapshots[name])
            return {name: self._epoch[name] for name in names}

    # ------------------------------------------------------------- durability

    def _maybe_compact_member(self, name, frame_len):
        image = self._files[name]
        size = os.fstat(image.fileno()).st_size
        group_tail = size - self._prefix_len[name]
        # Compact before appending once an uncompacted group tail exists and
        # another frame would grow it past one extra frame of slack.
        if group_tail > 0 and group_tail > frame_len + TRAILER.size:
            self._compact_member(name)

    def _read_prefix(self, image, prefix):
        image.seek(0)
        data = bytearray()
        remaining = prefix
        while remaining:
            chunk = image.read(min(1 << 20, remaining))
            if not chunk:
                raise DeviceError('image shrank during compaction')
            data.extend(chunk)
            remaining -= len(chunk)
        return bytes(data)

    def _rewrite_image(self, name, tail_builder):
        # Rewrite in place from in-memory state so no image-sized scratch file
        # is needed (the durable blocks already live in memory).  The file
        # descriptor, inode and exclusive flock stay valid for the group.
        image = self._files[name]
        image.flush()
        prefix = self._prefix_len[name]
        prefix_bytes = self._read_prefix(image, prefix)
        tail = tail_builder()
        image.seek(0)
        image.write(prefix_bytes)
        image.write(tail)
        image.flush()
        os.fsync(image.fileno())
        new_size = len(prefix_bytes) + len(tail)
        image.truncate(new_size)
        os.fsync(image.fileno())
        _fsync_dir(self._paths[name].parent)
        self._offset[name] = new_size
        return new_size

    def _compact_member(self, name):
        # While the group is open the image is the legacy BLK1/FLSH prefix
        # followed by one full-state GRP1 frame (plus its decision trailer);
        # only at close time is that state rewritten as ordinary FLSH frames so
        # a standalone ``Device`` can open the image.
        current_epoch = self._epoch[name]

        def build_tail():
            if current_epoch <= self._prefix_epoch[name]:
                return b''
            blocks = self._stable[name]
            header = FRAME.pack(_GROUP_MAGIC, current_epoch, len(blocks))
            chain = sha256(header)
            parts = [header]
            for address in sorted(blocks):
                entry = ADDRESS.pack(address) + blocks[address]
                parts.append(entry)
                chain.update(entry)
            digest = chain.digest()
            parts.append(digest)
            parts.append(TRAILER.pack(_GROUP_MAGIC, current_epoch, digest))
            return b''.join(parts)

        self._rewrite_image(name, build_tail)

    def _write_legacy_frames(self, blocks, first_epoch, last_epoch):
        parts = []
        for epoch in range(first_epoch, last_epoch + 1):
            header = FRAME.pack(b'FLSH', epoch, len(blocks))
            chain = sha256(header)
            parts.append(header)
            for address in sorted(blocks):
                entry = ADDRESS.pack(address) + blocks[address]
                parts.append(entry)
                chain.update(entry)
            parts.append(chain.digest())
        return b''.join(parts)

    def _finalize_member(self, name):
        # On close, rewrite the whole image as a pure BLK1/FLSH image so the
        # standalone ``Device`` entry can keep using it.
        current_epoch = self._epoch[name]

        def build_tail():
            if current_epoch <= self._prefix_epoch[name]:
                return b''
            return self._write_legacy_frames(
                self._stable[name],
                self._prefix_epoch[name] + 1, current_epoch)

        new_size = self._rewrite_image(name, build_tail)
        self._prefix_len[name] = new_size
        self._prefix_epoch[name] = current_epoch

    def _prepare(self, changed, snapshots):
        digests = {}
        for name in changed:
            blocks = snapshots[name]
            epoch = self._epoch[name] + 1
            header = FRAME.pack(_GROUP_MAGIC, epoch, len(blocks))
            chain = sha256(header)
            frame_len = FRAME.size + len(blocks) * (ADDRESS.size + self._sector_size) + 32
            self._maybe_compact_member(name, frame_len)
            image = self._files[name]
            image.seek(self._offset[name])
            image.write(header)
            for address in sorted(blocks):
                entry = ADDRESS.pack(address) + blocks[address]
                image.write(entry)
                chain.update(entry)
            digest = chain.digest()
            image.write(digest)
            image.flush()
            os.fsync(image.fileno())
            self._offset[name] = image.tell()
            digests[name] = (epoch, digest)
        return digests

    def _decide(self, changed):
        # The whole durable decision runs under the group lock: computing the
        # epoch vector, appending the checksummed decision entry, fsyncing it
        # and advancing the in-memory epochs are one synchronized step so that
        # disjoint concurrent barriers cannot record a stale vector.  The
        # checkpoint callbacks stay outside this critical section.
        with self._lock:
            self._log_seq += 1
            seq = self._log_seq
            epochs = []
            for name in self._names:
                epoch = self._epoch[name] + 1 if name in changed else self._epoch[name]
                epochs.append(epoch)
            epoch_bytes = struct.pack('!%dI' % len(self._names), *epochs)
            header = FRAME.pack(_LOG_MAGIC, seq, len(self._names))
            digest = sha256(self._log_prev + header + epoch_bytes).digest()
            log = self._log_file
            log.seek(0, os.SEEK_END)
            log.write(header + epoch_bytes + digest)
            log.flush()
            os.fsync(log.fileno())
            _fsync_dir(self._state_dir)
            self._log_prev = digest
            for name in changed:
                self._epoch[name] += 1
            result = dict(self._epoch)
            needs_compact = os.fstat(log.fileno()).st_size > _LOG_COMPACT_BYTES
            if needs_compact:
                self._compact_log_locked()
            return result

    def _compact_log_locked(self):
        # Called either while the group lock is held (_decide) or from close()
        # after every worker has stopped, so no concurrent access is possible.
        epochs = [self._epoch[name] for name in self._names]
        epoch_bytes = struct.pack('!%dI' % len(self._names), *epochs)
        header = FRAME.pack(_LOG_MAGIC, 1, len(self._names))
        digest = sha256(b'\x00' * 32 + header + epoch_bytes).digest()
        path = self._state_dir / 'group.log'
        tmp = path.with_name('group.log.tmp')
        with tmp.open('w+b') as handle:
            handle.write(header + epoch_bytes + digest)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
        self._log_file.close()
        self._log_file = path.open('r+b')
        self._log_seq = 1
        self._log_prev = digest

    def _commit_trailers(self, changed, prepared_digests):
        for name in changed:
            epoch, digest = prepared_digests[name]
            image = self._files[name]
            image.seek(self._offset[name])
            image.write(TRAILER.pack(_GROUP_MAGIC, epoch, digest))
            image.flush()
            os.fsync(image.fileno())
            self._offset[name] = image.tell()

    def _mark_failed(self, names):
        with self._lock:
            self._failed.update(names)
            self._cond.notify_all()

    # ----------------------------------------------------------------- close

    def _shutdown_files(self):
        for image in list(self._files.values()):
            try:
                image.close()
            except OSError:
                pass
        self._files.clear()
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closing = True
        self._executor.shutdown(wait=True)
        try:
            for name in self._names:
                if name in self._files:
                    self._finalize_member(name)
            if self._log_file is not None:
                self._compact_log_locked()
        finally:
            self._shutdown_files()
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            os.close(self._lock_fd)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
