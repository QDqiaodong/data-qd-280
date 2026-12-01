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
_MAX_BACKUPS = 2
_MAX_RESERVE = 32
_LOG_MAGIC = b'GLOG'
_GROUP_MAGIC = b'GRP1'
_JOURNAL_MAGIC = b'MJRN'
_MIRROR_MAP_MAGIC = b'MMAP'
_NAME_RE = re.compile(r'[A-Za-z0-9_-]{1,32}\Z')
_LOG_COMPACT_BYTES = 32 * 1024
_MIRROR_MAP = struct.Struct('!4sII32s')


class DeviceError(IOError):
    pass


class DeviceBusy(RuntimeError):
    pass


class BackupOverflow(DeviceError):
    """A barrier changed more retained sectors than a backup reserved."""


class MirrorNotReady(DeviceError):
    """The mirror cannot confirm a sector still holds the committed value."""


class _BackupHandle:
    """One receiver's point-in-time view of a subset of group members.

    The snapshot itself is the group's resident committed state captured at
    construction, so no image-sized copy is made.  Only the payloads that are
    genuinely unique to this backup are retained: sectors whose snapshot value
    is non-zero and whose current committed value has since diverged.  Sectors
    whose snapshot is zero need no storage at all -- the all-zero sector is
    synthesized at delivery time -- only a marker set so a changed zero sector
    is still delivered as the snapshot's zero instead of the new bytes.
    """

    ACTIVE = 'active'
    OVERFLOW = 'overflow'
    FAILED = 'failed'
    CLOSED = 'closed'
    COMPLETE = 'complete'

    __slots__ = ('_group', '_members', '_sectors', '_sector_size', '_reserve',
                 'epochs', 'sectors', 'sector_size', '_retained',
                 '_zero_changed', '_cursor', '_state')

    def __init__(self, group, members, sectors, sector_size, reserve,
                 snapshot_epochs):
        self._group = group
        self._members = members
        self._sectors = sectors
        self._sector_size = sector_size
        self._reserve = reserve
        # An independent copy of the captured epoch mapping.
        self.epochs = dict(snapshot_epochs)
        self.sectors = sectors
        self.sector_size = sector_size
        # (member, sector) -> unique snapshot payload, only for non-zero
        # snapshot values whose current committed value has diverged.
        self._retained = {}
        # Snapshot-zero sectors whose current committed value has diverged.
        self._zero_changed = set()
        # Flat cursor over members (sorted) x sectors (ascending).
        self._cursor = 0
        self._state = self.ACTIVE

    # ------------------------------------------------------------- lifecycle

    def _terminate(self, state):
        if self._state == self.ACTIVE:
            self._state = state
            self._retained.clear()
            self._zero_changed.clear()
            self._group._release_backup(self)

    # ------------------------------------------------------------ accounting

    def _note_view(self, member, sector, new_value):
        """Apply one sector change of a just-committed barrier.

        The overflow check runs only after every changed address has been
        noted, so the retained set always reflects the barrier's net effect on
        the post-barrier committed view: an address restored to its snapshot
        value in this barrier frees its slot before another changed address in
        the same barrier is counted.
        """
        if self._state != self.ACTIVE:
            return
        flat = self._members.index(member) * self._sectors + sector
        if flat < self._cursor:
            # Already delivered: never counts against the reserve again.
            return
        key = (member, sector)
        payload = self._retained.get(key)
        if payload is None and key not in self._zero_changed:
            # No divergence recorded yet, so the resident committed value is
            # still the snapshot value.
            payload = self._group._stable[member].get(sector)
        if payload is None or not any(payload):
            # Snapshot value is zero: retain no payload, just mark divergence
            # so the zero sector is synthesized correctly at delivery.
            if any(new_value):
                self._zero_changed.add(key)
            else:
                self._zero_changed.discard(key)
            return
        if new_value == payload:
            # Back to the snapshot value: the retained copy is no longer
            # unique and the slot is returned.
            self._retained.pop(key, None)
            return
        # A non-zero snapshot value has diverged (or stays divergent): the
        # unique old payload occupies one reserve slot.
        self._retained[key] = payload

    def _overflowed(self):
        return len(self._retained) > self._reserve

    # -------------------------------------------------------------- delivery

    def read_next(self, limit=32):
        if type(limit) is not int or not 1 <= limit <= 32:
            raise ValueError('limit must be an integer from 1 to 32')
        with self._group._cond:
            if self._state == self.OVERFLOW:
                raise BackupOverflow('backup reserve was exhausted by a barrier')
            if self._state in (self.FAILED, self.CLOSED):
                raise DeviceError('backup is no longer available')
            if self._state == self.COMPLETE:
                return ()
            zero = bytes(self._sector_size)
            batch = []
            group = self._group
            total = len(self._members) * self._sectors
            while len(batch) < limit and self._cursor < total:
                flat = self._cursor
                self._cursor += 1
                member = self._members[flat // self._sectors]
                sector = flat % self._sectors
                key = (member, sector)
                payload = self._retained.pop(key, None)
                if payload is not None:
                    # Delivering this unique old payload releases its slot.
                    self._zero_changed.discard(key)
                elif key in self._zero_changed:
                    self._zero_changed.discard(key)
                    payload = zero
                else:
                    payload = group._stable[member].get(sector, zero)
                batch.append((member, sector, payload))
            if self._cursor >= total:
                self._state = self.COMPLETE
                self._retained.clear()
                self._zero_changed.clear()
                group._release_backup(self)
            return tuple(batch)

    def close(self):
        with self._group._cond:
            if self._state == self.ACTIVE:
                self._state = self.CLOSED
                self._retained.clear()
                self._zero_changed.clear()
                self._group._release_backup(self)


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

    One member may additionally carry a local mirror: a fixed-size raw
    sector image rebuilt online from the committed view.  Sectors whose
    mirror bytes are confirmed current can be served from the mirror with
    ``read_mirror``; a barrier with ``require_mirror=True`` is admitted only
    when the whole mirror is confirmed and then keeps the mirror in lockstep
    with the barrier's durable result.
    """

    def __init__(self, members, *, state_dir, sectors, sector_size,
                 queue_limit=32, on_checkpoint=None, mirror=None,
                 on_mirror_checkpoint=None):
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
        if on_mirror_checkpoint is not None and not callable(on_mirror_checkpoint):
            raise ValueError('on_mirror_checkpoint must be callable')
        mirror_member, mirror_path = None, None
        if mirror is not None:
            if not isinstance(mirror, (list, tuple)) or len(mirror) != 2:
                raise ValueError('mirror must be a (member, path) pair')
            mirror_member, mirror_path = mirror
            if not isinstance(mirror_member, str) or mirror_member not in members:
                raise ValueError('mirror member must be one of the group members')
            if not isinstance(mirror_path, (str, Path)) or not str(mirror_path):
                raise ValueError('invalid mirror path')
            mirror_path = Path(mirror_path)
            mirror_abs = Path(os.path.abspath(str(mirror_path)))
            member_abs = {Path(os.path.abspath(str(path))) for path in paths}
            if mirror_abs in member_abs:
                raise ValueError('mirror path must differ from every member path')
            state_root = Path(os.path.abspath(str(state_dir)))
            if mirror_abs == state_root or state_root in mirror_abs.parents:
                raise ValueError('mirror path must be outside state_dir')

        self._names = tuple(sorted(names))
        self._paths = {name: Path(members[name]) for name in names}
        self._state_dir = Path(state_dir)
        self._sectors = sectors
        self._sector_size = sector_size
        self._queue_limit = queue_limit
        self._on_checkpoint = on_checkpoint
        self._mirror_member = mirror_member
        self._mirror_path = mirror_path
        self._on_mirror_checkpoint = on_mirror_checkpoint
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
        # Unfinished point-in-time backups (at most _MAX_BACKUPS at a time).
        self._backups = []
        # Optional mirror of one member: a raw sector image plus the set of
        # sectors whose mirror bytes are confirmed to equal the current
        # committed value.  ``_mirror_dirty`` tracks sectors evicted from the
        # confirmed set by an in-flight ordinary barrier until it publishes.
        self._mirror_file = None
        self._mirror_confirmed = set()
        self._mirror_dirty = set()
        self._mirror_first_enable = False
        self._config_encoded = None
        self._rebuild_running = False
        self._mirror_executor = (
            ThreadPoolExecutor(max_workers=1)
            if self._mirror_member is not None else None)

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
            self._open_mirror()
            self._recover()
            self._resolve_mirror_journal()
        except BaseException:
            self._executor.shutdown(wait=False)
            if self._mirror_executor is not None:
                self._mirror_executor.shutdown(wait=False)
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
        base_payload = {
            'version': 1,
            'members': [[name, str(self._paths[name])] for name in self._names],
            'sectors': self._sectors,
            'sector_size': self._sector_size,
        }
        payload = dict(base_payload)
        if self._mirror_member is not None:
            payload['mirror'] = [self._mirror_member, str(self._mirror_path)]
        self._config_encoded = json.dumps(payload, sort_keys=True).encode('utf-8')
        if config_path.exists():
            try:
                existing = json.loads(config_path.read_text('utf-8'))
            except (OSError, ValueError) as exc:
                raise DeviceError('group state is unreadable') from exc
            if existing == payload:
                self._mirror_first_enable = False
            elif self._mirror_member is not None and existing == base_payload:
                # Enabling the mirror for the first time on a group that
                # already has history: the mirror image must not exist yet.
                self._mirror_first_enable = True
            else:
                raise DeviceError('group configuration does not match stored state')
        else:
            self._mirror_first_enable = self._mirror_member is not None
            if not self._mirror_first_enable:
                self._atomic_write_state(config_path, self._config_encoded)
        # When the mirror is enabled for the first time the configuration is
        # only persisted after the mirror image and its map exist, so a stored
        # mirror configuration always has its files in place.
        log_path = self._state_dir / 'group.log'
        self._log_file = log_path.open('r+b') if log_path.exists() else log_path.open('x+b')

    def _write_group_config(self):
        self._atomic_write_state(self._state_dir / 'group.json',
                                 self._config_encoded)

    def _open_mirror(self):
        if self._mirror_member is None:
            return
        path = self._mirror_path
        if self._mirror_first_enable:
            if path.exists():
                raise DeviceError('mirror image path already exists')
            path.parent.mkdir(parents=True, exist_ok=True)
            # The mirror starts as a fixed-size all-zero raw sector image;
            # nothing is copied and no sector is confirmed yet.
            self._mirror_file = path.open('x+b')
            try:
                fcntl.flock(self._mirror_file.fileno(),
                            fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self._mirror_file.close()
                self._mirror_file = None
                raise DeviceError('mirror image is already in use')
            try:
                self._mirror_file.truncate(self._sectors * self._sector_size)
                self._mirror_file.flush()
                os.fsync(self._mirror_file.fileno())
            except BaseException:
                self._mirror_file.close()
                self._mirror_file = None
                raise
            _fsync_dir(path.parent)
            self._mirror_confirmed = set()
            self._persist_mirror_map()
            self._write_group_config()
            return
        try:
            self._mirror_file = path.open('r+b')
        except FileNotFoundError:
            raise DeviceError('mirror image is missing') from None
        try:
            fcntl.flock(self._mirror_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._mirror_file.close()
            self._mirror_file = None
            raise DeviceError('mirror image is already in use')
        expected = self._sectors * self._sector_size
        if os.fstat(self._mirror_file.fileno()).st_size != expected:
            raise DeviceError('mirror image size does not match group geometry')
        self._mirror_confirmed = self._load_mirror_map()

    def _atomic_write_state(self, path, body):
        tmp = path.with_name(path.name + '.tmp')
        with tmp.open('w+b') as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)

    # ---------------------------------------------------------- mirror state

    def _persist_mirror_map(self):
        # Rewrite the confirmed-sector bitmap atomically.  Called with the
        # group lock held whenever other requests may be running.
        bitmap = bytearray((self._sectors + 7) // 8)
        for sector in self._mirror_confirmed:
            bitmap[sector >> 3] |= 1 << (sector & 7)
        header = _MIRROR_MAP.pack(
            _MIRROR_MAP_MAGIC, self._sectors, self._sector_size,
            self._mirror_member.encode('ascii').ljust(32, b'\x00'))
        body = header + bytes(bitmap)
        try:
            self._atomic_write_state(self._state_dir / 'mirror.map',
                                     body + sha256(body).digest())
        except OSError as exc:
            raise DeviceError(str(exc)) from exc

    def _load_mirror_map(self):
        path = self._state_dir / 'mirror.map'
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise DeviceError('mirror map is unreadable') from exc
        bitmap_len = (self._sectors + 7) // 8
        if len(data) != _MIRROR_MAP.size + bitmap_len + 32:
            raise DeviceError('mirror map is corrupt')
        magic, sectors, sector_size, raw_name = _MIRROR_MAP.unpack_from(data)
        name = raw_name.split(b'\x00', 1)[0].decode('ascii')
        if (magic != _MIRROR_MAP_MAGIC or sectors != self._sectors
                or sector_size != self._sector_size
                or name != self._mirror_member):
            raise DeviceError('mirror map does not match group configuration')
        if sha256(data[:-32]).digest() != data[-32:]:
            raise DeviceError('mirror map is corrupt')
        bitmap = data[_MIRROR_MAP.size:-32]
        return {sector for sector in range(self._sectors)
                if bitmap[sector >> 3] & (1 << (sector & 7))}

    def _write_mirror_journal(self, epoch, blocks):
        # Journal a dual-copy barrier's mirror update before the group
        # decision so recovery can replay or discard it in lockstep with the
        # member frames.  The rename makes the journal appear atomically.
        header = FRAME.pack(_JOURNAL_MAGIC, epoch, len(blocks))
        chain = sha256(header)
        parts = [header]
        for address in sorted(blocks):
            entry = ADDRESS.pack(address) + blocks[address]
            parts.append(entry)
            chain.update(entry)
        parts.append(chain.digest())
        tmp = self._state_dir / 'mirror.journal.tmp'
        with tmp.open('w+b') as handle:
            handle.write(b''.join(parts))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, self._state_dir / 'mirror.journal')
        _fsync_dir(self._state_dir)

    def _read_mirror_journal(self):
        path = self._state_dir / 'mirror.journal'
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise DeviceError('mirror journal is unreadable') from exc
        if len(data) < FRAME.size + 32:
            raise DeviceError('mirror journal is corrupt')
        magic, epoch, count = FRAME.unpack_from(data)
        if magic != _JOURNAL_MAGIC or not 0 < count <= self._sectors:
            raise DeviceError('mirror journal is corrupt')
        blocks = {}
        chain = sha256(data[:FRAME.size])
        pos = FRAME.size
        for _ in range(count):
            entry = data[pos:pos + ADDRESS.size + self._sector_size]
            if len(entry) != ADDRESS.size + self._sector_size:
                raise DeviceError('mirror journal is corrupt')
            address = ADDRESS.unpack_from(entry)[0]
            if address >= self._sectors or address in blocks:
                raise DeviceError('mirror journal is corrupt')
            blocks[address] = entry[ADDRESS.size:]
            chain.update(entry)
            pos += ADDRESS.size + self._sector_size
        digest = data[pos:pos + 32]
        if len(digest) != 32 or pos + 32 != len(data) or chain.digest() != digest:
            raise DeviceError('mirror journal is corrupt')
        return epoch, blocks

    def _delete_mirror_journal(self):
        try:
            os.unlink(str(self._state_dir / 'mirror.journal'))
        except FileNotFoundError:
            pass
        _fsync_dir(self._state_dir)

    def _apply_mirror_blocks(self, blocks):
        fd = self._mirror_file.fileno()
        try:
            for sector, body in sorted(blocks.items()):
                os.pwrite(fd, body, sector * self._sector_size)
            os.fsync(fd)
        except OSError as exc:
            raise DeviceError(str(exc)) from exc

    def _resolve_mirror_journal(self):
        """Reconcile a leftover dual-copy barrier journal.

        Runs at open (after member recovery) and at clean close.  A journal
        whose epoch was never decided is dropped: the mirror image is only
        written after the decision, so it still holds the pre-barrier bytes
        and every confirmed sector stays valid.  A decided journal is
        reconciled sector by sector against the committed view: matching
        sectors are (re)applied to the image, while sectors the committed
        view no longer agrees with leave the confirmed set until a rebuild
        re-verifies them.
        """
        if self._mirror_member is None:
            return
        for stray in ('mirror.journal.tmp', 'mirror.map.tmp'):
            try:
                os.unlink(str(self._state_dir / stray))
            except FileNotFoundError:
                pass
        path = self._state_dir / 'mirror.journal'
        if not path.exists():
            return
        epoch, blocks = self._read_mirror_journal()
        member = self._mirror_member
        current = self._epoch[member]
        if epoch == current + 1:
            pass
        elif epoch == current:
            zero = bytes(self._sector_size)
            stable = self._stable[member]
            matched = {}
            stale = []
            for sector, body in blocks.items():
                if stable.get(sector, zero) == body:
                    matched[sector] = body
                else:
                    stale.append(sector)
            if matched:
                self._apply_mirror_blocks(matched)
            if stale:
                for sector in stale:
                    self._mirror_confirmed.discard(sector)
                self._persist_mirror_map()
        else:
            raise DeviceError('mirror journal does not match group state')
        self._delete_mirror_journal()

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

    def flush(self, names, *, require_mirror=False):
        if not isinstance(names, (list, tuple)) or not 1 <= len(names) <= _MAX_MEMBERS:
            raise ValueError('expected 1 to 8 member names')
        if len(set(names)) != len(names):
            raise ValueError('duplicate member in barrier')
        for name in names:
            self._check_member(name)
        if type(require_mirror) is not bool:
            raise ValueError('require_mirror must be a boolean')
        if require_mirror and (self._mirror_member is None
                               or self._mirror_member not in names):
            raise ValueError('require_mirror barrier must include the mirrored member')
        ordered = tuple(sorted(names))
        return self._accept(ordered, self._do_flush, ordered, require_mirror)

    def rebuild_mirror(self, member, *, limit=32):
        """Rebuild one batch of the local mirror from the committed view.

        Each step confirms up to ``limit`` of the lowest-numbered sectors
        whose mirror bytes are not yet known to equal the source member's
        current committed value.  Steps run on the mirror's own worker: they
        never occupy a request queue slot and never block foreground
        requests.  Only one step may be in flight; a concurrent call raises
        ``DeviceBusy`` synchronously.
        """
        self._check_member(member)
        if self._mirror_member is None or member != self._mirror_member:
            raise ValueError('member has no mirror in this group')
        if type(limit) is not int or not 1 <= limit <= 32:
            raise ValueError('limit must be an integer from 1 to 32')
        with self._lock:
            if self._closing or self._closed:
                raise DeviceError('group is closing')
            if self._rebuild_running:
                raise DeviceBusy('a mirror rebuild step is already in progress')
            self._rebuild_running = True
        try:
            future = self._mirror_executor.submit(self._rebuild_step, member, limit)
        except BaseException:
            with self._lock:
                self._rebuild_running = False
            raise

        def release(_future):
            with self._lock:
                self._rebuild_running = False

        future.add_done_callback(release)
        return future

    def _rebuild_step(self, member, limit):
        zero = bytes(self._sector_size)
        with self._lock:
            if member in self._failed:
                raise DeviceError('member requires reopen after failed barrier')
            candidates = []
            captured = {}
            for sector in range(self._sectors):
                if sector not in self._mirror_confirmed:
                    candidates.append(sector)
                    captured[sector] = self._stable[member].get(sector, zero)
                    if len(candidates) == limit:
                        break
        if not candidates:
            return {'copied': 0, 'remaining': 0}
        if self._on_mirror_checkpoint is not None:
            try:
                self._on_mirror_checkpoint('after_capture', member, tuple(candidates))
            except Exception as exc:
                raise DeviceError(f'mirror checkpoint failed: {exc}') from exc
        try:
            self._apply_mirror_blocks(captured)
        except OSError as exc:
            raise DeviceError(str(exc)) from exc
        with self._lock:
            if member in self._failed:
                raise DeviceError('member requires reopen after failed barrier')
            copied = 0
            for sector in candidates:
                # Only sectors whose committed value still equals the
                # captured bytes may become readable; anything changed or
                # invalidated since the capture is left for a later step.
                if sector in self._mirror_dirty:
                    continue
                if self._stable[member].get(sector, zero) != captured[sector]:
                    continue
                self._mirror_confirmed.add(sector)
                copied += 1
            if copied:
                self._persist_mirror_map()
            remaining = self._sectors - len(self._mirror_confirmed)
        return {'copied': copied, 'remaining': remaining}

    def read_mirror(self, member, sector):
        """Read one sector from the mirror image.

        The future fails with ``MirrorNotReady`` unless the group can confirm
        the mirror bytes still hold the current committed value.
        """
        self._check_member(member)
        if self._mirror_member is None or member != self._mirror_member:
            raise ValueError('member has no mirror in this group')
        if type(sector) is not int or not 0 <= sector < self._sectors:
            raise ValueError('sector out of bounds')
        return self._accept((member,), self._do_read_mirror, member, sector)

    def _do_read_mirror(self, member, sector):
        with self._lock:
            if member in self._failed:
                raise DeviceError('member requires reopen after failed barrier')
            if sector not in self._mirror_confirmed:
                raise MirrorNotReady('mirror sector is not confirmed current')
        try:
            data = os.pread(self._mirror_file.fileno(), self._sector_size,
                            sector * self._sector_size)
        except OSError as exc:
            raise DeviceError(str(exc)) from exc
        if len(data) != self._sector_size:
            raise DeviceError('mirror image is unreadable')
        return data

    def begin_backup(self, names, *, reserve_sectors=32):
        """Capture a consistent committed snapshot for later batch delivery.

        The request runs through the ordinary group queue, so the snapshot
        observes the same per-member ordering as every other request, but it
        leaves the queue as soon as the handle exists: pulling sectors and a
        slow receiver never occupy a request slot.  At most two backups may be
        unfinished at once; when the request reaches the front of the queue
        with no slot left its future fails with ``DeviceBusy``.
        """
        if not isinstance(names, (list, tuple)) or not 1 <= len(names) <= _MAX_MEMBERS:
            raise ValueError('expected 1 to 8 member names')
        if len(set(names)) != len(names):
            raise ValueError('duplicate member in backup')
        for name in names:
            self._check_member(name)
        if type(reserve_sectors) is not int or not 0 <= reserve_sectors <= _MAX_RESERVE:
            raise ValueError('reserve_sectors must be an integer from 0 to 32')
        ordered = tuple(sorted(names))
        return self._accept(ordered, self._do_begin_backup,
                            ordered, reserve_sectors)

    def _do_begin_backup(self, names, reserve_sectors):
        with self._lock:
            if set(names) & self._failed:
                raise DeviceError('member requires reopen after failed barrier')
            if len(self._backups) >= _MAX_BACKUPS:
                raise DeviceBusy('two backups are already in progress')
            snapshot_epochs = {name: self._epoch[name] for name in names}
            handle = _BackupHandle(self, names, self._sectors,
                                   self._sector_size, reserve_sectors,
                                   snapshot_epochs)
            self._backups.append(handle)
            return handle

    def _release_backup(self, handle):
        # Called with the group lock held.
        try:
            self._backups.remove(handle)
        except ValueError:
            pass
        self._cond.notify_all()

    def _apply_view_to_backups(self, changed, snapshots):
        """Charge a committed barrier against every unfinished backup.

        Runs under the group lock before the resident committed state is
        updated, so a payload not yet retained is still observable as the
        snapshot value.  Backups whose reserve cannot hold the net change are
        terminated with ``BackupOverflow`` without affecting the barrier or
        the other backups.
        """
        if not self._backups:
            return
        for handle in list(self._backups):
            members = handle._members
            for name in changed:
                if name not in members:
                    continue
                for sector, new_value in snapshots[name].items():
                    handle._note_view(name, sector, new_value)
        for handle in list(self._backups):
            if handle._overflowed():
                handle._terminate(_BackupHandle.OVERFLOW)

    def _do_flush(self, names, require_mirror):
        mirror = self._mirror_member
        with self._lock:
            if set(names) & self._failed:
                raise DeviceError('member requires reopen after failed barrier')
            if require_mirror and len(self._mirror_confirmed) != self._sectors:
                # Refused before any staging is consumed: no epoch moves and
                # no member is left needing recovery.
                raise MirrorNotReady('mirror is not fully synchronized')
            snapshots = {}
            for name in names:
                if self._pending[name]:
                    snapshots[name] = dict(self._pending[name])
                    self._pending[name].clear()
        if not snapshots:
            with self._lock:
                return {name: self._epoch[name] for name in names}
        changed = tuple(sorted(snapshots))
        mirror_blocks = snapshots.get(mirror) if require_mirror else None
        dirtied = ()
        if not require_mirror and mirror is not None and mirror in snapshots:
            dirtied = tuple(snapshots[mirror])
        try:
            if dirtied:
                # An ordinary barrier never waits for the mirror: sectors it
                # overwrites leave the confirmed set (durably, before the
                # group decision) and a later rebuild re-confirms them.
                with self._lock:
                    self._mirror_dirty.update(dirtied)
                    removed = False
                    for sector in dirtied:
                        if sector in self._mirror_confirmed:
                            self._mirror_confirmed.discard(sector)
                            removed = True
                    if removed:
                        self._persist_mirror_map()
            prepared_digests = self._prepare(changed, snapshots)
            if mirror_blocks is not None:
                self._write_mirror_journal(self._epoch[mirror] + 1, mirror_blocks)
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
            if dirtied:
                with self._lock:
                    self._mirror_dirty.difference_update(dirtied)
            self._mark_failed(names)
            raise
        with self._lock:
            # Account against backup reserves against the post-barrier view
            # before the new bytes become the resident committed state.
            self._apply_view_to_backups(changed, snapshots)
            for name in changed:
                self._stable[name].update(snapshots[name])
            if dirtied:
                self._mirror_dirty.difference_update(dirtied)
            result = {name: self._epoch[name] for name in names}
        if mirror_blocks is not None:
            # A dual-copy barrier only succeeds once the physical mirror
            # also holds this barrier's committed bytes; the journal covers
            # a process exit anywhere in between.
            try:
                self._apply_mirror_blocks(mirror_blocks)
                self._delete_mirror_journal()
            except BaseException:
                self._mark_failed(names)
                raise
        return result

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
            failed = set(names)
            self._failed.update(failed)
            for handle in list(self._backups):
                if set(handle._members) & failed:
                    handle._terminate(_BackupHandle.FAILED)
            self._cond.notify_all()

    # ----------------------------------------------------------------- close

    def _shutdown_files(self):
        for image in list(self._files.values()):
            try:
                image.close()
            except OSError:
                pass
        self._files.clear()
        if self._mirror_file is not None:
            try:
                self._mirror_file.close()
            except OSError:
                pass
            self._mirror_file = None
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
        # An in-flight mirror rebuild step finishes before the group closes.
        if self._mirror_executor is not None:
            self._mirror_executor.shutdown(wait=True)
        # Unfinished backups die with the group; fully delivered handles keep
        # their completed state.  Closing does not wait for any receiver.
        with self._lock:
            for handle in list(self._backups):
                handle._terminate(_BackupHandle.FAILED)
        try:
            for name in self._names:
                if name in self._files:
                    self._finalize_member(name)
            if self._log_file is not None:
                self._compact_log_locked()
            self._resolve_mirror_journal()
        finally:
            self._shutdown_files()
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            os.close(self._lock_fd)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
