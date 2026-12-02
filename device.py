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
_MAX_RESTORE_RECORDS = 16384
_MAX_RESTORE_PAYLOAD = 16 * 1024 * 1024
_MAX_PUSH_BATCH = 32
_LOG_MAGIC = b'GLOG'
_GROUP_MAGIC = b'GRP1'
_JOURNAL_MAGIC = b'MJRN'
_MIRROR_MAP_MAGIC = b'MMAP'
_RECLAIM_MAGIC = b'RCLM'
_RESTORE_MAGIC = b'RST1'
_TAIL_STATE_NAME = 'tail.json'
_RECLAIM_JOURNAL_NAME = 'reclaim.journal'
_RECLAIM_CANDIDATE_PREFIX = 'reclaim-'
_RESTORE_JOURNAL_NAME = 'restore.journal'
_RESTORE_SPOOL_PREFIX = 'restore-'
_RESTORE_SPOOL_SUFFIX = '.spool'
_NAME_RE = re.compile(r'[A-Za-z0-9_-]{1,32}\Z')
_LOG_COMPACT_BYTES = 32 * 1024
_MIRROR_MAP = struct.Struct('!4sII32s')
_RECLAIM_HEAD = struct.Struct('!4sQQII')
_RECLAIM_NAME = struct.Struct('!32s')
# Restore spool entry header: one-byte member-name length, ASCII name, then a
# four-byte big-endian sector number followed by the sector payload.
_SPOOL_NAME_LEN = struct.Struct('!B')
_SPOOL_SECTOR = struct.Struct('!I')
_RESTORE_JOURNAL_HEAD = struct.Struct('!4sI32s')

_TAIL_QUOTA_MIN_BYTES = 4096
_TAIL_QUOTA_MAX_BYTES = 1024 * 1024 * 1024
_RECLAIM_COPY_CHUNK = 64 * 1024


class DeviceError(IOError):
    pass


class DeviceBusy(RuntimeError):
    pass


class BackupOverflow(DeviceError):
    """A barrier changed more retained sectors than a backup reserved."""


class MirrorNotReady(DeviceError):
    """The mirror cannot confirm a sector still holds the committed value."""


class TailQuotaExceeded(DeviceError):
    """A barrier would grow a quota member's tail beyond its limit.

    The refusal happens before any staged sector is consumed or any frame is
    prepared, so staging, committed values and epochs are untouched.
    """


class RestoreInvalid(DeviceError):
    """A pushed restore record is malformed, out of order, or the complete
    patch fails its declared counts or digest.

    A push-time failure terminates the whole reception immediately; a
    count/digest failure is reported by the ``commit()`` future.  An invalid
    patch never changes committed bytes, staging, epochs or readable copies.
    """


class RestoreConflict(DeviceError):
    """The patch overlaps an ordinary write published after the restore's
    starting point or an address still holding ordinary staging.

    The refusal happens before the restore touches any durable commit,
    replica confirmation or quota allowance, and never quarantines a member.
    """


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


class _RestoreHandle:
    """One producer's online cross-member patch restore.

    Incoming records are streamed straight into per-member spool files in the
    member image directories, so the complete patch is never held in memory.
    The handle retains only the declared counts and digest, per-member push
    counters and the strict-order watermark.  ``commit`` re-reads the spools,
    which is also what lets a producer discard every batch as soon as
    ``push`` returns and lets a reopened group finish a decided restore
    without receiving any batch again.
    """

    ACTIVE = 'active'      # accepting pushes, or idle between operations
    WORKING = 'working'    # a commit attempt is running on a queue worker
    CLOSED = 'closed'      # explicitly abandoned before any decision
    DONE = 'done'          # durably committed
    INVALID = 'invalid'    # terminated by an invalid patch or an error

    __slots__ = ('_group', '_id', '_counts', '_digest', '_members',
                 '_state', '_lock', '_cond', '_files', '_pushed',
                 '_last_key', '_origin_epoch', '_written', '_decided')

    def __init__(self, group, restore_id, counts, ordered, digest,
                 spool_files, origin_epoch):
        self._group = group
        self._id = restore_id
        # An independent copy of the declared member -> record counts.
        self._counts = dict(counts)
        self._digest = digest
        self._members = ordered
        self._state = self.ACTIVE
        self._lock = Lock()
        self._cond = Condition(self._lock)
        self._files = spool_files
        self._pushed = {name: 0 for name in ordered}
        self._last_key = None
        # Per-member epoch at the restore's starting point.
        self._origin_epoch = dict(origin_epoch)
        # Sectors published by ordinary flushes after the starting point.
        # Only mutated under the group lock; the commit request's queue
        # ordering guarantees the set is frozen while the commit runs.
        self._written = {name: set() for name in ordered}
        # Set once the durable group decision for this restore is recorded.
        self._decided = False

    # ------------------------------------------------------------- lifecycle

    def _release(self):
        # Called with the handle lock held.  Returning the group slot lets a
        # later begin_restore proceed; the cond waiters cover a close that
        # races a commit worker.
        self._group._release_restore(self)
        self._cond.notify_all()

    def _terminate(self, state):
        with self._lock:
            if self._state != self.ACTIVE:
                return
            self._close_files()
            self._group._delete_restore_spools(self._id, self._members)
            self._state = state
            self._release()

    def _close_files(self):
        files, self._files = self._files, {}
        for handle in files.values():
            try:
                handle.close()
            except OSError:
                pass

    def _abandon(self):
        """Group-close path: drop an undecided reception and its aux data.

        Called only after the request executor has drained, so no commit is
        running.  A decided-but-unfinished restore keeps its journal and
        spools for the resolver; every other state releases its aux data.
        """
        with self._lock:
            if self._state in (self.DONE, self.INVALID, self.CLOSED):
                self._close_files()
                return
            if getattr(self, '_decided', False):
                # The durable decision outlives this open: leave the spool
                # files and journal in place for reopen reconciliation.
                self._close_files()
                return
            self._close_files()
            self._group._delete_restore_spools(self._id, self._members)
            self._state = self.CLOSED
            self._release()

    # -------------------------------------------------------------- producer

    def _check_live(self):
        if self._state != self.ACTIVE:
            raise DeviceError('restore handle is no longer available')
        if self._group._closed or self._group._closing:
            raise DeviceError('group is closing')

    def push(self, records):
        if not isinstance(records, (list, tuple)) or not 1 <= len(records) <= _MAX_PUSH_BATCH:
            raise ValueError('push expects a batch of 1 to 32 records')
        group = self._group
        with self._lock:
            # A handle that is not actively receiving (a commit is running,
            # the handle ended, or the group is closing) is rejected without
            # touching the spool files, which a running commit may be reading.
            self._check_live()
            touched = set()
            try:
                for item in records:
                    if not isinstance(item, (list, tuple)) or len(item) != 3:
                        raise RestoreInvalid(
                            'each record must be a (member, sector, body) tuple')
                    member, sector, body = item
                    if not isinstance(member, str) or member not in self._counts:
                        raise RestoreInvalid(
                            'record member is not part of the restore')
                    if type(sector) is not int or not 0 <= sector < group._sectors:
                        raise RestoreInvalid('record sector is out of bounds')
                    if not isinstance(body, bytes) or len(body) != group._sector_size:
                        raise RestoreInvalid(
                            'record body must be one complete sector')
                    key = (member, sector)
                    if self._last_key is not None and key <= self._last_key:
                        raise RestoreInvalid(
                            'records must be strictly increasing by (member, sector)')
                    if self._pushed[member] >= self._counts[member]:
                        raise RestoreInvalid(
                            'member received more records than declared')
                    name_bytes = member.encode('ascii')
                    entry = (_SPOOL_NAME_LEN.pack(len(name_bytes)) + name_bytes
                             + _SPOOL_SECTOR.pack(sector) + body)
                    self._files[member].write(entry)
                    touched.add(member)
                    self._pushed[member] += 1
                    self._last_key = key
                for member in touched:
                    self._files[member].flush()
            except RestoreInvalid:
                # Malformed input ends the whole reception immediately.
                # (RestoreInvalid is an OSError subclass, so it must be
                # caught before the generic persistence-fault handler.)
                self._close_files()
                group._delete_restore_spools(self._id, self._members)
                self._state = self.INVALID
                self._release()
                raise
            except OSError as exc:
                # A persistence fault terminates the reception; no valid
                # record beyond the fault can be trusted.
                self._close_files()
                group._delete_restore_spools(self._id, self._members)
                self._state = self.INVALID
                self._release()
                raise DeviceError(str(exc)) from exc
        return None

    def commit(self):
        with self._lock:
            self._check_live()
            if self._state != self.ACTIVE:
                raise DeviceError('restore handle is no longer available')
        return self._group._accept(self._members,
                                   self._group._do_restore_commit, self)

    def close(self):
        with self._lock:
            if self._state == self.WORKING:
                self._cond.wait_for(lambda: self._state != self.WORKING)
            if self._state == self.ACTIVE:
                self._close_files()
                self._group._delete_restore_spools(self._id, self._members)
                self._state = self.CLOSED
                self._release()

    # ------------------------------------------------------------ spool reads

    def _iter_spool(self, member):
        """Yield ``(sector, body, raw)`` tuples from one member's spool.

        ``raw`` is the exact digest-input byte span of the record, so callers
        can verify the declared digest without copying the payload again.
        """
        yield from self._group._iter_spool_path(
            self._group._spool_path(self._id, member), member)

    def _iter_spool_batches(self, member, limit=_MAX_PUSH_BATCH):
        """Stream one member's spool in bounded batches for commit time."""
        batch = []
        for sector, body, raw in self._iter_spool(member):
            batch.append((sector, body, raw))
            if len(batch) >= limit:
                yield batch
                batch = []
        if batch:
            yield batch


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
                 on_mirror_checkpoint=None, tail_quota=None,
                 on_reclaim_checkpoint=None, on_restore_checkpoint=None):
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
        if on_reclaim_checkpoint is not None and not callable(on_reclaim_checkpoint):
            raise ValueError('on_reclaim_checkpoint must be callable')
        if on_restore_checkpoint is not None and not callable(on_restore_checkpoint):
            raise ValueError('on_restore_checkpoint must be callable')
        quota_member, quota_limit = None, None
        if tail_quota is not None:
            if not isinstance(tail_quota, (list, tuple)) or len(tail_quota) != 2:
                raise ValueError('tail_quota must be a (member, limit_bytes) pair')
            quota_member, quota_limit = tail_quota
            if not isinstance(quota_member, str) or quota_member not in members:
                raise ValueError('tail quota member must be one of the group members')
            if type(quota_limit) is not int or not (
                    _TAIL_QUOTA_MIN_BYTES <= quota_limit
                    <= _TAIL_QUOTA_MAX_BYTES):
                raise ValueError(
                    'tail quota limit_bytes must be an integer from 4096 to 1 GiB')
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
        self._on_reclaim_checkpoint = on_reclaim_checkpoint
        self._on_restore_checkpoint = on_restore_checkpoint
        # The single unfinished online restore for this group open, plus the
        # id counter for naming its auxiliary spool files.  The slot is held
        # from begin_restore until the handle ends; pushes and the wait for
        # the next batch never occupy a group queue slot.
        self._restore = None
        self._restore_seq = 0
        # At most one member carries a tail quota.  ``meter`` is the quota
        # accounting of the post-protected-prefix tail: every admitted
        # non-empty barrier charges the contract's append-space estimate
        # (88 bytes of frame overhead plus one 4+sector_size entry per distinct
        # staged sector), which is a conservative upper bound on the bytes the
        # GRP1 prepare frame and decision trailer actually append.  At open it
        # is re-grounded in the image's real logical tail length.
        self._quota = None
        if quota_member is not None:
            self._quota = {
                'member': quota_member,
                'limit': quota_limit,
                'protected_len': None,
                'protected_epoch': None,
                'meter': 0,
            }
        # Final committed view of each member's fixed protected BLK1 prefix,
        # captured at quota takeover and used to compute reclaim divergence.
        self._prefix_view = {}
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
            self._resolve_restore()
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
        if self._quota is not None:
            payload['tail_quota'] = [self._quota['member'],
                                     self._quota['limit']]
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
            if self._quota is not None and name == self._quota['member']:
                self._recover_quota_member(name, image, prepared)
                continue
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
        if self._quota is not None:
            q = self._quota
            # Re-ground after reconciliation may have sealed a missing
            # decision trailer or truncated an undecided prepare frame.
            q['meter'] = max(0, os.fstat(self._files[q['member']].fileno()).st_size
                             - q['protected_len'])

    def _discard_prepare(self, name, frame_start):
        image = self._files[name]
        image.seek(frame_start)
        image.truncate()
        image.flush()
        os.fsync(image.fileno())
        image.seek(frame_start)
        self._offset[name] = frame_start

    # ------------------------------------------------------------- tail quota

    def _quota_candidate_path(self, name):
        return self._paths[name].parent / f'{_RECLAIM_CANDIDATE_PREFIX}{name}.tail'

    def _quota_candidate_tmp(self, name):
        return self._paths[name].parent / f'{_RECLAIM_CANDIDATE_PREFIX}{name}.tail.tmp'

    def _tail_meta_path(self):
        return self._state_dir / _TAIL_STATE_NAME

    def _reclaim_journal_path(self):
        return self._state_dir / _RECLAIM_JOURNAL_NAME

    def _persist_tail_meta(self, protected_len, protected_epoch):
        body = json.dumps({
            'version': 1,
            'member': self._quota['member'],
            'protected_len': protected_len,
            'protected_epoch': protected_epoch,
        }, sort_keys=True).encode('utf-8')
        self._atomic_write_state(self._tail_meta_path(), body)

    def _load_tail_meta(self):
        path = self._tail_meta_path()
        if not path.exists():
            return None
        try:
            meta = json.loads(path.read_text('utf-8'))
        except (OSError, ValueError) as exc:
            raise DeviceError('tail quota state is unreadable') from exc
        if (meta.get('version') != 1
                or meta.get('member') != self._quota['member']
                or type(meta.get('protected_len')) is not int
                or type(meta.get('protected_epoch')) is not int
                or meta['protected_len'] < 12
                or meta['protected_epoch'] < 0):
            raise DeviceError('tail quota state does not match group configuration')
        return meta['protected_len'], meta['protected_epoch']

    @staticmethod
    def _quota_append_need(distinct_sectors, sector_size):
        # Contract admission cost: GRP1 prepare fixed overhead (header plus
        # checksum) and the decision trailer, charged as 88 bytes, plus one
        # 4-byte address and sector payload per distinct staged sector.
        return 88 + distinct_sectors * (ADDRESS.size + sector_size)

    @staticmethod
    def _reclaim_target(n, d, sector_size):
        if n <= 0:
            return 0
        return 44 * n + (ADDRESS.size + sector_size) * max(n, d)

    def _build_compact_frames(self, n, diff):
        """Distribute the needed entries over ``n`` legal FLSH frames.

        Exactly ``max(n, d)`` sector entries are emitted: every one of the
        ``n`` epoch frames gets at least one entry and every sector that
        diverges from the protected-prefix view is carried with its current
        bytes.  Round-robin placement covers all frames when ``d >= n``; when
        ``d < n`` the uncovered frames receive a harmless current-value
        filler entry.  The encoded size is exactly the reclaim target.
        """
        frames = [[] for _ in range(n)]
        for index, (sector, body) in enumerate(diff):
            frames[index % n].append((sector, body))
        filler_sector = 0
        filler_body = self._stable[self._quota['member']].get(
            filler_sector, bytes(self._sector_size))
        for frame in frames:
            if not frame:
                frame.append((filler_sector, filler_body))
        return frames

    def _write_compact_tail(self, handle, frames, base_epoch, hasher=None):
        """Write ``frames`` as chained legacy FLSH frames to ``handle``.

        Returns the number of bytes written.  ``hasher``, when given, is
        updated with every emitted byte so the caller can checksum the file
        without reading it back.
        """
        total = 0
        epoch = base_epoch
        for entries in frames:
            epoch += 1
            ordered = sorted(entries, key=lambda item: item[0])
            header = FRAME.pack(b'FLSH', epoch, len(ordered))
            chain = sha256(header)
            handle.write(header)
            if hasher is not None:
                hasher.update(header)
            total += len(header)
            for address, body in ordered:
                entry = ADDRESS.pack(address) + body
                handle.write(entry)
                chain.update(entry)
                if hasher is not None:
                    hasher.update(entry)
                total += len(entry)
            digest = chain.digest()
            handle.write(digest)
            if hasher is not None:
                hasher.update(digest)
            total += len(digest)
        return total

    def _parse_protected_prefix(self, image, protected_len, protected_epoch):
        """Validate and reconstruct the fixed BLK1 prefix byte range.

        The range ``[0, protected_len)`` must be the geometry header followed
        by a contiguous chain of complete checksummed FLSH frames whose final
        epoch is ``protected_epoch``.  Complete corrupt frames keep raising
        ``DeviceError``; nothing is truncated here because bytes after the
        boundary belong to the quota tail.
        """
        sectors, sector_size = self._sectors, self._sector_size
        config = GEOMETRY.pack(b'BLK1', sectors, sector_size)
        image.seek(0)
        if protected_len < len(config) or image.read(len(config)) != config:
            raise DeviceError('invalid protected prefix or geometry mismatch')
        stable, epoch, pos = {}, 0, len(config)
        while pos < protected_len:
            image.seek(pos)
            header = image.read(FRAME.size)
            if len(header) < FRAME.size:
                raise DeviceError('truncated protected prefix frame header')
            magic, frame_epoch, count = FRAME.unpack(header)
            if magic != b'FLSH' or frame_epoch != epoch + 1 \
                    or not 0 < count <= sectors:
                raise DeviceError('invalid protected prefix barrier header')
            blocks = {}
            chain = sha256(header)
            frame_end = pos + FRAME.size
            for _ in range(count):
                entry = image.read(ADDRESS.size + sector_size)
                if len(entry) != ADDRESS.size + sector_size:
                    raise DeviceError('truncated protected prefix frame entry')
                address = ADDRESS.unpack_from(entry)[0]
                if address >= sectors or address in blocks:
                    raise DeviceError('invalid address in protected prefix frame')
                blocks[address] = entry[ADDRESS.size:]
                chain.update(entry)
                frame_end += len(entry)
            digest = image.read(32)
            if len(digest) != 32:
                raise DeviceError('truncated protected prefix checksum')
            frame_end += 32
            if chain.digest() != digest:
                raise DeviceError('corrupt protected prefix barrier checksum')
            if frame_end > protected_len:
                raise DeviceError('protected prefix boundary does not match frames')
            stable.update(blocks)
            epoch = frame_epoch
            pos = frame_end
        if pos != protected_len or epoch != protected_epoch:
            raise DeviceError('protected prefix boundary does not match state')
        return stable

    def _recover_quota_tail(self, name, image, protected_len, base_epoch,
                            prefix_stable):
        """Parse the post-protected region of a quota member image.

        The region may contain compact legacy FLSH frames written by reclaim or
        close finalization and/or the original GRP1 prepare/trailer frames of
        group barriers.  Returns ``(current_epoch, prepared)`` with the same
        ``prepared`` descriptor shape as ``_recover_group_tail``.
        """
        sector_size = self._sector_size
        stable = dict(prefix_stable)
        self._stable[name] = stable
        epoch = base_epoch
        prepared = None
        frame_start = protected_len
        while True:
            frame_start = image.tell()
            header = image.read(FRAME.size)
            if not header:
                return epoch, prepared
            if len(header) < FRAME.size:
                break
            magic, frame_epoch, count = FRAME.unpack(header)
            if magic == b'FLSH':
                if frame_epoch != epoch + 1 or not 0 < count <= self._sectors:
                    raise DeviceError('invalid quota tail barrier header')
                blocks = {}
                chain = sha256(header)
                for _ in range(count):
                    entry = image.read(ADDRESS.size + sector_size)
                    if len(entry) != ADDRESS.size + sector_size:
                        break
                    address = ADDRESS.unpack_from(entry)[0]
                    if address >= self._sectors or address in blocks:
                        raise DeviceError('invalid address in quota tail frame')
                    blocks[address] = entry[ADDRESS.size:]
                    chain.update(entry)
                if len(blocks) != count:
                    break
                digest = image.read(32)
                if len(digest) < 32 or chain.digest() != digest:
                    if len(digest) < 32:
                        break
                    raise DeviceError('corrupt quota tail barrier checksum')
                stable.update(blocks)
                epoch = frame_epoch
                prepared = None
                continue
            if magic != _GROUP_MAGIC or frame_epoch <= base_epoch \
                    or not 0 < count <= self._sectors:
                raise DeviceError('invalid group barrier header')
            is_snapshot = frame_epoch > epoch + 1
            blocks = {}
            chain = sha256(header)
            for _ in range(count):
                entry = image.read(ADDRESS.size + sector_size)
                if len(entry) != ADDRESS.size + sector_size:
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
                return epoch, (frame_epoch, blocks, frame_digest, frame_start)
            if len(trailer) < TRAILER.size:
                break
            t_magic, t_epoch, t_digest = TRAILER.unpack(trailer)
            if t_magic != _GROUP_MAGIC or t_epoch != frame_epoch \
                    or t_digest != frame_digest:
                raise DeviceError('invalid group barrier trailer')
            if is_snapshot:
                stable.clear()
                stable.update(blocks)
            else:
                stable.update(blocks)
            epoch = frame_epoch
            prepared = None
        # An incomplete terminal frame is an interrupted attempt: drop it.
        image.seek(frame_start)
        image.truncate()
        image.flush()
        os.fsync(image.fileno())
        image.seek(frame_start)
        return epoch, prepared

    def _read_reclaim_journal(self):
        path = self._reclaim_journal_path()
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise DeviceError('reclaim journal is unreadable') from exc
        if len(data) < _RECLAIM_HEAD.size + _RECLAIM_NAME.size + 32 + 32:
            raise DeviceError('reclaim journal is corrupt')
        body, outer = data[:-32], data[-32:]
        if sha256(body).digest() != outer:
            raise DeviceError('reclaim journal is corrupt')
        magic, new_size, tail_len, n, d = _RECLAIM_HEAD.unpack_from(data, 0)
        name = _RECLAIM_NAME.unpack_from(data, _RECLAIM_HEAD.size)[0]
        name = name.split(b'\x00', 1)[0].decode('ascii')
        tail_digest = data[_RECLAIM_HEAD.size + _RECLAIM_NAME.size:
                           _RECLAIM_HEAD.size + _RECLAIM_NAME.size + 32]
        if magic != _RECLAIM_MAGIC or name != self._quota['member'] \
                or tail_len < 0 or n < 0 or d < 0 \
                or new_size != self._quota['protected_len'] + tail_len:
            raise DeviceError('reclaim journal does not match quota state')
        return {'new_size': new_size, 'tail_len': tail_len, 'n': n, 'd': d,
                'digest': tail_digest}

    def _write_reclaim_journal(self, protected_len, target_len, n, d,
                               tail_digest):
        name = self._quota['member'].encode('ascii')
        body = (_RECLAIM_HEAD.pack(_RECLAIM_MAGIC, protected_len + target_len,
                                   target_len, n, d)
                + _RECLAIM_NAME.pack(name.ljust(32, b'\x00'))
                + tail_digest)
        record = body + sha256(body).digest()
        self._atomic_write_state(self._reclaim_journal_path(), record)

    def _delete_reclaim_artifacts(self, name, *, journal=True, candidate=True):
        if journal:
            try:
                os.unlink(str(self._reclaim_journal_path()))
            except FileNotFoundError:
                pass
            try:
                os.unlink(str(self._state_dir / (_RECLAIM_JOURNAL_NAME + '.tmp')))
            except FileNotFoundError:
                pass
            _fsync_dir(self._state_dir)
        if candidate:
            for path in (self._quota_candidate_path(name),
                         self._quota_candidate_tmp(name)):
                try:
                    os.unlink(str(path))
                except FileNotFoundError:
                    pass
            _fsync_dir(self._paths[name].parent)

    def _install_reclaim_candidate(self, name, journal):
        """Shorten the main image to the decided candidate tail.

        The protected prefix ``[0, protected_len)`` is never rewritten; the
        candidate tail is copied over the region from the protected boundary
        and the file is truncated to the decided logical length.  The operation
        is idempotent: redoing it after a crash converges on the same image.
        """
        q = self._quota
        protected_len = q['protected_len']
        target_len = journal['tail_len']
        new_size = journal['new_size']
        candidate = self._quota_candidate_path(name)
        try:
            digest = sha256()
            with candidate.open('rb') as handle:
                actual_len = 0
                while True:
                    chunk = handle.read(_RECLAIM_COPY_CHUNK)
                    if not chunk:
                        break
                    digest.update(chunk)
                    actual_len += len(chunk)
            if actual_len != target_len or digest.digest() != journal['digest']:
                raise DeviceError('reclaim candidate is missing or corrupt')
        except OSError as exc:
            raise DeviceError(str(exc)) from exc
        image = self._files[name]
        try:
            image.flush()
            with candidate.open('rb') as handle:
                image.seek(protected_len)
                while True:
                    chunk = handle.read(_RECLAIM_COPY_CHUNK)
                    if not chunk:
                        break
                    image.write(chunk)
            image.flush()
            os.fsync(image.fileno())
            image.truncate(new_size)
            image.flush()
            os.fsync(image.fileno())
            _fsync_dir(self._paths[name].parent)
        except OSError as exc:
            raise DeviceError(str(exc)) from exc
        self._offset[name] = new_size
        q['meter'] = target_len

    def _resolve_reclaim_decision(self, name):
        """Finish a durable reclaim decision left by an exited/failed process.

        Runs at group open and at clean close.  A journal without a decision is
        impossible (the journal IS the decision); an uncommitted candidate from
        a before-decision interruption is discarded together with its temps.
        """
        for stray in (_RECLAIM_JOURNAL_NAME + '.tmp',):
            try:
                os.unlink(str(self._state_dir / stray))
            except FileNotFoundError:
                pass
        journal_path = self._reclaim_journal_path()
        if not journal_path.exists():
            # No decided reclaim: drop any candidate material from an
            # interrupted before_commit attempt and its temporary file.
            self._delete_reclaim_artifacts(name, journal=False, candidate=True)
            return
        journal = self._read_reclaim_journal()
        self._install_reclaim_candidate(name, journal)
        self._delete_reclaim_artifacts(name)

    def _recover_quota_member(self, name, image, prepared):
        q = self._quota
        meta = self._load_tail_meta()
        if meta is None:
            # First quota takeover of an existing BLK1 image (or a fresh
            # image whose recovery header was just written): the whole valid
            # BLK1/FLSH prefix is the fixed protected prefix.
            image.seek(0)
            prefix_stable, protected_epoch, protected_len = _recover_blk1_prefix(
                image, self._sectors, self._sector_size)
            q['protected_len'] = protected_len
            q['protected_epoch'] = protected_epoch
            self._persist_tail_meta(protected_len, protected_epoch)
        else:
            protected_len, protected_epoch = meta
            q['protected_len'] = protected_len
            q['protected_epoch'] = protected_epoch
            # A decided reclaim from a crashed process must complete before
            # the tail is parsed.
            self._resolve_reclaim_decision(name)
            prefix_stable = self._parse_protected_prefix(
                image, protected_len, protected_epoch)
        self._prefix_view[name] = prefix_stable
        self._prefix_len[name] = q['protected_len']
        self._prefix_epoch[name] = q['protected_epoch']
        current_epoch, prepared[name] = self._recover_quota_tail(
            name, image, q['protected_len'], q['protected_epoch'],
            prefix_stable)
        self._epoch[name] = current_epoch
        self._offset[name] = image.tell()
        # Re-ground the quota meter in the real logical tail after recovery.
        q['meter'] = max(0, os.fstat(image.fileno()).st_size
                         - q['protected_len'])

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

    def reclaim_member(self, member):
        """Explicitly reclaim the append history of a tail-quota member.

        Runs through the group queue in this member's request order.  The
        committed bytes and epochs are unchanged; only the protected prefix
        after which history is appended is rewritten into a shorter chain of
        legal BLK1/FLSH frames.  Returns a future resolving to
        ``{'before': tail_bytes, 'after': tail_bytes}``.  A reclaim that frees
        nothing resolves with the same actual occupancy twice and does not
        fire the reclaim checkpoint.
        """
        self._check_member(member)
        if self._quota is None or member != self._quota['member']:
            raise ValueError('member has no tail quota configured')
        with self._lock:
            if self._closing or self._closed:
                raise DeviceError('group is closing')
        return self._accept((member,), self._do_reclaim, member)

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

    # ----------------------------------------------------------- restore API

    def begin_restore(self, counts, digest):
        """Begin an online cross-member patch restore.

        The request enters the ordinary group queue over the members named in
        ``counts``.  When it reaches the front it records this restore's
        starting point and returns a handle; the request leaves the queue
        immediately, so pushing batches and waiting for the next batch never
        hold a queue slot or a member lock.  At most one restore may be
        unfinished per group -- a request whose turn arrives with the slot
        occupied fails its future with ``DeviceBusy``.
        """
        if not isinstance(counts, dict) or not 1 <= len(counts) <= _MAX_MEMBERS:
            raise ValueError('counts must be a mapping of 1 to 8 members')
        total_records = 0
        total_payload = 0
        for name, count in counts.items():
            self._check_member(name)
            if type(count) is not int or not 0 < count <= self._sectors:
                raise ValueError('each restore count must be a positive integer '
                                 'no larger than the member sector count')
            total_records += count
            total_payload += count * self._sector_size
        if len(counts) != len(set(counts)):
            raise ValueError('duplicate member in restore counts')
        if total_records > _MAX_RESTORE_RECORDS:
            raise ValueError('a restore may contain at most 16384 records')
        if total_payload > _MAX_RESTORE_PAYLOAD:
            raise ValueError('a restore payload may be at most 16 MiB')
        if not isinstance(digest, bytes) or len(digest) != 32:
            raise ValueError('digest must be exactly 32 SHA-256 bytes')
        ordered = tuple(sorted(counts))
        return self._accept(ordered, self._do_begin_restore,
                            ordered, counts, digest)

    def _spool_path(self, restore_id, member):
        return (self._paths[member].parent
                / f'{_RESTORE_SPOOL_PREFIX}{restore_id:08d}-{member}{_RESTORE_SPOOL_SUFFIX}')

    def _delete_restore_spools(self, restore_id, members):
        for member in members:
            path = self._spool_path(restore_id, member)
            try:
                os.unlink(str(path))
            except FileNotFoundError:
                pass
            except OSError:
                pass
        for member in members:
            _fsync_dir(self._paths[member].parent)

    def _release_restore(self, handle):
        with self._lock:
            if self._restore is handle:
                self._restore = None
            self._cond.notify_all()

    def _do_begin_restore(self, ordered, counts, digest):
        with self._lock:
            if set(ordered) & self._failed:
                raise DeviceError('member requires reopen after failed barrier')
            if self._restore is not None:
                raise DeviceBusy('a restore is already in progress')
            restore_id = self._restore_seq
            self._restore_seq += 1
            origin_epoch = {name: self._epoch[name] for name in ordered}
        spool_files = {}
        try:
            for member in ordered:
                path = self._spool_path(restore_id, member)
                path.parent.mkdir(parents=True, exist_ok=True)
                # Exclusive create: a name collision with leftover auxiliary
                # data fails loudly instead of silently overwriting it.
                spool_files[member] = path.open('x+b')
        except OSError as exc:
            for handle in spool_files.values():
                handle.close()
            self._delete_restore_spools(restore_id, ordered)
            raise DeviceError(str(exc)) from exc
        handle = _RestoreHandle(self, restore_id, counts, ordered, digest,
                                spool_files, origin_epoch)
        with self._lock:
            # Re-check under the lock: nothing else could have claimed the
            # slot while the files were opened because the queue serializes
            # requests touching these members and the slot is single.
            if self._restore is not None:
                handle._close_files()
                self._delete_restore_spools(restore_id, ordered)
                raise DeviceBusy('a restore is already in progress')
            self._restore = handle
        return handle

    def _do_restore_commit(self, handle):
        members = handle._members
        # A commit attempt occupies the handle; a normal failure or success
        # ends it, while the retryable quota refusal leaves it active.
        with handle._lock:
            if handle._state != _RestoreHandle.ACTIVE:
                raise DeviceError('restore handle is no longer available')
            handle._state = _RestoreHandle.WORKING
        try:
            result = self._run_restore_commit(handle)
        except TailQuotaExceeded:
            # Retryable: the complete patch stays in the handle and spools.
            with handle._lock:
                handle._state = _RestoreHandle.ACTIVE
                handle._cond.notify_all()
            raise
        except BaseException:
            decided = getattr(handle, '_decided', False)
            with handle._lock:
                handle._close_files()
                # After the durable decision the spools must survive for
                # reopen replay; before it, the aux data is released.
                if not decided:
                    self._delete_restore_spools(handle._id, members)
                handle._state = _RestoreHandle.INVALID
                self._release_restore(handle)
                handle._cond.notify_all()
            raise
        with handle._lock:
            handle._close_files()
            self._delete_restore_spools(handle._id, members)
            handle._state = _RestoreHandle.DONE
            self._release_restore(handle)
            handle._cond.notify_all()
        return result

    def _run_restore_commit(self, handle):
        members = handle._members
        sector_size = self._sector_size

        # 1. Validate declared counts and recompute the digest straight from
        # the spool files, streaming one batch at a time so the complete
        # patch is never resident.  Only the address set per member is kept;
        # the payloads stay on disk until each frame is written.
        hasher = sha256()
        addresses = {}
        for member in members:
            count = 0
            sectors = []
            last_sector = -1
            for sector, _body, raw in handle._iter_spool(member):
                hasher.update(raw)
                if sector <= last_sector:
                    raise RestoreInvalid('restore spool is not strictly increasing')
                sectors.append(sector)
                last_sector = sector
                count += 1
            if count != handle._counts[member]:
                raise RestoreInvalid(
                    f'member {member} restore count {count} does not match '
                    f'declared {handle._counts[member]}')
            addresses[member] = sectors
        if hasher.digest() != handle._digest:
            raise RestoreInvalid('restore digest does not match the patch')

        # 2. Conflict check against foreground writes since the starting
        # point.  Published ordinary flushes and still-staged ordinary writes
        # both reject the whole restore before anything durable is touched.
        with self._lock:
            if set(members) & self._failed:
                raise DeviceError('member requires reopen after failed barrier')
            for member in members:
                written = handle._written[member]
                staged = self._pending[member]
                for sector in addresses[member]:
                    if sector in written or sector in staged:
                        raise RestoreConflict(
                            f'restore address {member}/{sector} was written '
                            'after the restore starting point or is still staged')

        # 3. Tail-quota admission, after validation and conflict judgment but
        # before persistence begins, using the contract append allowance.
        quota_charge = None
        if self._quota is not None and self._quota['member'] in members:
            q = self._quota
            need = self._quota_append_need(handle._counts[q['member']],
                                           sector_size)
            with self._lock:
                if q['meter'] + need > q['limit']:
                    raise TailQuotaExceeded(
                        f"member {q['member']} tail quota "
                        f"{q['limit']} bytes exceeded")
            quota_charge = (q['member'], need)

        # 4. Evict mirrored restore addresses from the confirmed set before
        # the prepare frames, exactly like an ordinary barrier.
        mirror = self._mirror_member
        dirtied = ()
        if mirror is not None and mirror in members:
            dirtied = tuple(addresses[mirror])
            with self._lock:
                self._mirror_dirty.update(dirtied)
                removed = False
                for sector in dirtied:
                    if sector in self._mirror_confirmed:
                        self._mirror_confirmed.discard(sector)
                        removed = True
                if removed:
                    self._persist_mirror_map()

        changed = members
        prepared_digests = None
        prepare_offsets = {name: self._offset[name] for name in members}
        try:
            # 5. Persist the restore decision journal, then prepare every
            # member frame from the spool so the decision can be replayed on
            # reopen without any batch being sent again.
            self._write_restore_journal(handle)
            prepared_digests = self._prepare_restore(handle, addresses)
            if self._on_restore_checkpoint is not None:
                try:
                    self._on_restore_checkpoint('after_prepare', changed)
                except Exception as exc:
                    if isinstance(exc, OSError):
                        raise DeviceError(str(exc)) from exc
                    raise DeviceError(f'restore checkpoint failed: {exc}') from exc
            # 6. The group log makes the decision durable; every involved
            # member advances exactly one epoch.
            self._decide(changed)
            handle._decided = True
            if self._on_restore_checkpoint is not None:
                try:
                    self._on_restore_checkpoint('after_decision', changed)
                except Exception as exc:
                    if isinstance(exc, OSError):
                        raise DeviceError(str(exc)) from exc
                    raise DeviceError(f'restore checkpoint failed: {exc}') from exc
            self._commit_trailers(changed, prepared_digests)
        except BaseException:
            if dirtied:
                with self._lock:
                    self._mirror_dirty.difference_update(dirtied)
            if not getattr(handle, '_decided', False):
                # Before the decision: discard the prepared frames so the old
                # committed bytes and epochs stay serviceable in this group.
                self._discard_restore_prepare(handle, prepared_digests,
                                              prepare_offsets)
                raise
            # After the decision: only the involved members are poisoned until
            # reopen, which completes the decided restore from local data.
            self._mark_failed(changed)
            raise

        # 7. Publish the new resident view and account against backups,
        # streaming the payloads a batch at a time.
        with self._lock:
            for member in changed:
                for batch in handle._iter_spool_batches(member):
                    for sector, body, _raw in batch:
                        if self._backups:
                            for backup in list(self._backups):
                                if member in backup._members:
                                    backup._note_view(member, sector, body)
                        self._stable[member][sector] = body
            for backup in list(self._backups):
                if backup._overflowed():
                    backup._terminate(_BackupHandle.OVERFLOW)
            if quota_charge is not None:
                qname, need = quota_charge
                self._quota['meter'] += need
            if dirtied:
                self._mirror_dirty.difference_update(dirtied)
            result = {name: self._epoch[name] for name in members}

        # 8. A mirrored member follows the restore in lockstep through the
        # same journal/replay guarantee as an ordinary dual-copy barrier.
        if mirror is not None and mirror in members:
            try:
                for batch in handle._iter_spool_batches(mirror):
                    self._apply_mirror_blocks(
                        {sector: body for sector, body, _raw in batch})
            except BaseException:
                self._mark_failed(changed)
                raise
        # The journal and spools have served their purpose on the happy path.
        self._delete_restore_journal()
        return result

    # ------------------------------------------------------ restore durable

    def _restore_journal_path(self):
        return self._state_dir / _RESTORE_JOURNAL_NAME

    def _write_restore_journal(self, handle):
        """Persist everything reopen needs to finish a decided restore.

        The journal carries the member list, the declared counts, the
        per-member origin epochs and the patch digest; the payload itself
        stays in the per-member spool files.  A checksum makes the whole
        record self-validating and the atomic rename makes its appearance
        all-or-nothing.  At reopen, a member whose decision-log epoch is
        still at its origin never decided and the whole reception is
        discarded; a member one epoch past its origin is reconciled.
        """
        parts = [_RESTORE_JOURNAL_HEAD.pack(
            _RESTORE_MAGIC, len(handle._members), handle._digest)]
        for member in handle._members:
            name = member.encode('ascii')
            parts.append(_SPOOL_NAME_LEN.pack(len(name)))
            parts.append(name)
            parts.append(struct.pack('!I', handle._counts[member]))
            parts.append(struct.pack('!I', handle._origin_epoch[member]))
        body = b''.join(parts)
        record = body + sha256(body).digest()
        self._atomic_write_state(self._restore_journal_path(), record)

    def _read_restore_journal(self):
        path = self._restore_journal_path()
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise DeviceError('restore journal is unreadable') from exc
        if len(data) < _RESTORE_JOURNAL_HEAD.size + 32:
            raise DeviceError('restore journal is corrupt')
        body, outer = data[:-32], data[-32:]
        if sha256(body).digest() != outer:
            raise DeviceError('restore journal is corrupt')
        magic, count, digest = _RESTORE_JOURNAL_HEAD.unpack_from(body, 0)
        if magic != _RESTORE_MAGIC or not 1 <= count <= _MAX_MEMBERS:
            raise DeviceError('restore journal is corrupt')
        pos = _RESTORE_JOURNAL_HEAD.size
        members, counts, origins = [], {}, {}
        for _ in range(count):
            if pos + 1 > len(body):
                raise DeviceError('restore journal is corrupt')
            name_len = body[pos]
            pos += 1
            name = body[pos:pos + name_len]
            pos += name_len
            if pos + 8 > len(body):
                raise DeviceError('restore journal is corrupt')
            declared = struct.unpack_from('!I', body, pos)[0]
            origin = struct.unpack_from('!I', body, pos + 4)[0]
            pos += 8
            if len(name) != name_len or not 0 < declared <= self._sectors:
                raise DeviceError('restore journal is corrupt')
            member = name.decode('ascii')
            if member not in self._epoch or member in counts:
                raise DeviceError('restore journal does not match group members')
            members.append(member)
            counts[member] = declared
            origins[member] = origin
        if pos != len(body):
            raise DeviceError('restore journal is corrupt')
        return tuple(members), counts, origins, digest

    def _delete_restore_journal(self):
        try:
            os.unlink(str(self._restore_journal_path()))
        except FileNotFoundError:
            pass
        _fsync_dir(self._state_dir)

    def _prepare_restore(self, handle, addresses):
        """Append one GRP1 prepare frame per involved member from the spools.

        Mirrors ``_prepare`` but streams the payloads from the spool rather
        than relying on resident patch bytes, so a prepared frame is fully
        reconstructible from local auxiliary data after a process exit and
        the working set never grows with the patch size.
        """
        digests = {}
        for member in handle._members:
            count = len(addresses[member])
            epoch = self._epoch[member] + 1
            header = FRAME.pack(_GROUP_MAGIC, epoch, count)
            chain = sha256(header)
            frame_len = FRAME.size + count * (ADDRESS.size + self._sector_size) + 32
            if self._quota is None or member != self._quota['member']:
                self._maybe_compact_member(member, frame_len)
            image = self._files[member]
            image.seek(self._offset[member])
            image.write(header)
            for sector, body, _raw in handle._iter_spool(member):
                entry = ADDRESS.pack(sector) + body
                image.write(entry)
                chain.update(entry)
            digest = chain.digest()
            image.write(digest)
            image.flush()
            os.fsync(image.fileno())
            self._offset[member] = image.tell()
            digests[member] = (epoch, digest)
        return digests

    def _discard_restore_prepare(self, handle, prepared_digests,
                                 prepare_offsets):
        """Roll back an undecided prepare so the old bytes stay serviceable."""
        if prepared_digests is None:
            self._delete_restore_journal()
            return
        for member in handle._members:
            start = prepare_offsets[member]
            image = self._files[member]
            image.seek(start)
            image.truncate()
            image.flush()
            os.fsync(image.fileno())
            image.seek(start)
            self._offset[member] = start
        self._delete_restore_journal()

    def _load_restore_spool(self, restore_id, member, count, digest_state):
        """Validate one spool during reopen and return its sector blocks."""
        path = self._spool_path(restore_id, member)
        blocks = {}
        last_sector = -1
        seen = 0
        for sector, body, raw in self._iter_spool_path(path, member):
            digest_state['hasher'].update(raw)
            if sector <= last_sector or sector in blocks:
                raise DeviceError('restore spool is corrupt')
            blocks[sector] = body
            last_sector = sector
            seen += 1
        if seen != count:
            raise DeviceError('restore spool is missing records')
        return blocks

    def _iter_spool_path(self, path, member):
        sector_size = self._sector_size
        with path.open('rb') as handle:
            while True:
                head = handle.read(_SPOOL_NAME_LEN.size)
                if not head:
                    return
                if len(head) != _SPOOL_NAME_LEN.size:
                    raise DeviceError('restore spool is truncated')
                name_len = _SPOOL_NAME_LEN.unpack(head)[0]
                rest = handle.read(name_len + _SPOOL_SECTOR.size + sector_size)
                if len(rest) != name_len + _SPOOL_SECTOR.size + sector_size:
                    raise DeviceError('restore spool is truncated')
                if rest[:name_len] != member.encode('ascii'):
                    raise DeviceError('restore spool is corrupt')
                sector = _SPOOL_SECTOR.unpack_from(rest, name_len)[0]
                if sector >= self._sectors:
                    raise DeviceError('restore spool sector is out of bounds')
                body = rest[name_len + _SPOOL_SECTOR.size:]
                yield sector, body, head + rest

    def _resolve_restore(self):
        """Finish or discard restore auxiliary material at group open.

        Runs after member-frame and decision-log recovery, which already
        parse and seal ordinary ``GRP1`` frames against the decision log.
        This resolver only owns the restore-specific auxiliary data:

        * a journal whose decision never reached the group log is an
          abandoned reception -- member recovery has already truncated its
          undecided prepare frames, so the spools and journal are removed and
          the old committed bytes/epochs remain;
        * a decided restore whose frames member recovery already adopted
          (sealed trailer, or a prepared frame sealed from the log) just
          needs its resident view reconciled and aux data removed;
        * a decided restore whose member frame was never prepared is written
          from the spools now, advancing the member exactly once.
        No batch ever has to be re-sent by the producer.
        """
        for stray in (_RESTORE_JOURNAL_NAME + '.tmp',):
            try:
                os.unlink(str(self._state_dir / stray))
            except FileNotFoundError:
                pass
        journal_path = self._restore_journal_path()
        if not journal_path.exists():
            # No durable decision: drop spool material from an interrupted
            # before-decision reception or an abandoned handle at close.
            self._sweep_restore_spools()
            return
        members, counts, origins, digest = self._read_restore_journal()
        log_epochs = self._log_decided_epochs()
        # Classify each member against its recorded origin epoch.  A member
        # whose decision-log epoch is still the origin never decided (an
        # exit before the group decision); one epoch past the origin is the
        # decided restore, whether or not member recovery has already adopted
        # its frame.
        decided_members = []
        orphan_members = []
        for member in members:
            origin = origins[member]
            decided_epoch = log_epochs[member]
            if decided_epoch >= origin + 1:
                decided_members.append(member)
            else:
                orphan_members.append(member)
        if orphan_members and decided_members:
            raise DeviceError(
                'restore journal does not match the group decision log')
        if orphan_members:
            # Interrupted before the group decision: release all aux data.
            restore_id = self._find_restore_id(members[0])
            self._delete_restore_journal()
            self._delete_restore_spools(restore_id, members)
            return
        restore_id = self._find_restore_id(members[0])
        hasher = sha256()
        spool_blocks = {}
        for member in members:
            spool_blocks[member] = self._load_restore_spool(
                restore_id, member, counts[member], {'hasher': hasher})
        if hasher.digest() != digest:
            raise DeviceError('restore spool does not match its journal digest')
        for member in members:
            current = self._epoch[member]
            decided_epoch = log_epochs[member]
            if decided_epoch == current:
                # Member recovery already adopted the restore frame; make the
                # resident view match the decision exactly.
                self._stable[member].update(spool_blocks[member])
            elif decided_epoch == current + 1:
                # The decision is durable but no frame reached the image:
                # install it deterministically from the local spool.
                self._install_restore_member(member, spool_blocks[member],
                                             decided_epoch)
            else:
                raise DeviceError(
                    f'member {member} restore state does not match decision log')
        self._delete_restore_journal()
        self._delete_restore_spools(restore_id, members)

    def _log_decided_epochs(self):
        decided = {name: 0 for name in self._names}
        log = self._log_file
        log.seek(0)
        prev = b'\x00' * 32
        while True:
            header = log.read(FRAME.size)
            if not header:
                return decided
            magic, _seq, count = FRAME.unpack(header)
            if magic != _LOG_MAGIC or count != len(self._names):
                raise DeviceError('invalid group decision log header')
            epoch_bytes = log.read(count * 4)
            digest = log.read(32)
            if len(epoch_bytes) < count * 4 or len(digest) < 32:
                raise DeviceError('truncated group decision log')
            if sha256(prev + header + epoch_bytes).digest() != digest:
                raise DeviceError('corrupt group decision log')
            epochs = struct.unpack('!%dI' % count, epoch_bytes)
            for name, epoch in zip(self._names, epochs):
                decided[name] = epoch
            prev = digest

    def _find_restore_id(self, member):
        for path in sorted(self._paths[member].parent.glob(
                f'{_RESTORE_SPOOL_PREFIX}*{_RESTORE_SPOOL_SUFFIX}')):
            middle = path.name[len(_RESTORE_SPOOL_PREFIX):
                               -len(_RESTORE_SPOOL_SUFFIX)]
            rid_text, _sep, member_name = middle.partition('-')
            if member_name == member:
                try:
                    return int(rid_text)
                except ValueError:
                    continue
        raise DeviceError('restore spool is missing')

    def _sweep_restore_spools(self):
        seen = set()
        for name in self._names:
            directory = self._paths[name].parent
            for path in directory.glob(f'{_RESTORE_SPOOL_PREFIX}*{_RESTORE_SPOOL_SUFFIX}'):
                if path in seen:
                    continue
                seen.add(path)
                try:
                    os.unlink(str(path))
                except FileNotFoundError:
                    pass
            _fsync_dir(directory)

    def _install_restore_member(self, member, blocks, frame_epoch):
        """Write and seal a restore frame when only the decision survived."""
        image = self._files[member]
        header = FRAME.pack(_GROUP_MAGIC, frame_epoch, len(blocks))
        chain = sha256(header)
        image.seek(self._offset[member])
        image.write(header)
        for sector in sorted(blocks):
            entry = ADDRESS.pack(sector) + blocks[sector]
            image.write(entry)
            chain.update(entry)
        digest = chain.digest()
        image.write(digest)
        image.write(TRAILER.pack(_GROUP_MAGIC, frame_epoch, digest))
        image.flush()
        os.fsync(image.fileno())
        self._offset[member] = image.tell()
        self._stable[member].update(blocks)
        self._epoch[member] = frame_epoch

    def _do_flush(self, names, require_mirror):
        mirror = self._mirror_member
        quota_charge = None
        with self._lock:
            if set(names) & self._failed:
                raise DeviceError('member requires reopen after failed barrier')
            if require_mirror and len(self._mirror_confirmed) != self._sectors:
                # Refused before any staging is consumed: no epoch moves and
                # no member is left needing recovery.
                raise MirrorNotReady('mirror is not fully synchronized')
            if self._quota is not None and self._quota['member'] in names:
                q = self._quota
                staged = self._pending[q['member']]
                if staged:
                    # Tail admission runs after the mirror readiness verdict and
                    # before any staging is consumed or frame prepared.  Equality
                    # with the limit is admitted.
                    need = self._quota_append_need(
                        len(staged), self._sector_size)
                    if q['meter'] + need > q['limit']:
                        raise TailQuotaExceeded(
                            f"member {q['member']} tail quota "
                            f"{q['limit']} bytes exceeded")
                    quota_charge = (q['member'], need)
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
            # An online restore conflicts if an ordinary flush published any
            # of its addresses after the restore's starting point; repeated
            # overwrites, including A->B->A, all count as written.
            if self._restore is not None:
                restore = self._restore
                for name in changed:
                    if name in restore._written:
                        restore._written[name].update(snapshots[name].keys())
            for name in changed:
                self._stable[name].update(snapshots[name])
            if quota_charge is not None:
                qname, need = quota_charge
                if qname in changed:
                    self._quota['meter'] += need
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

    def _do_reclaim(self, member):
        q = self._quota
        with self._lock:
            if member in self._failed:
                raise DeviceError('member requires reopen after failed barrier')
            protected_len = q['protected_len']
            protected_epoch = q['protected_epoch']
            current_epoch = self._epoch[member]
            current_view = dict(self._stable[member])
            prefix_view = self._prefix_view[member]
            sector_size = self._sector_size
            image = self._files[member]
            old_size = os.fstat(image.fileno()).st_size
            meter_before = q['meter']
        before_actual = old_size - protected_len
        n = current_epoch - protected_epoch
        zero = bytes(sector_size)
        diff = []
        for sector in range(self._sectors):
            current_value = current_view.get(sector, zero)
            prefix_value = prefix_view.get(sector, zero)
            if current_value != prefix_value:
                diff.append((sector, current_value))
        d = len(diff)
        target = self._reclaim_target(n, d, sector_size)

        if n <= 0 or before_actual == target:
            # Nothing releasable: report the real occupancy twice and never
            # invoke the checkpoint or touch the image.
            return {'before': before_actual, 'after': before_actual}

        frames = self._build_compact_frames(n, diff)
        candidate = self._quota_candidate_path(member)
        tmp_candidate = self._quota_candidate_tmp(member)
        # Discard candidate material left by an earlier interrupted attempt.
        self._delete_reclaim_artifacts(member, journal=False, candidate=True)

        # Stage the complete shortened candidate in the image directory,
        # streaming the frames so working memory does not grow with the prefix
        # or the previous tail.  Its logical size is exactly ``target``.
        tail_hasher = sha256()
        try:
            with tmp_candidate.open('w+b') as handle:
                written = self._write_compact_tail(
                    handle, frames, protected_epoch, tail_hasher)
                handle.flush()
                os.fsync(handle.fileno())
            if written != target:
                raise DeviceError('reclaim candidate size does not match target')
            os.replace(tmp_candidate, candidate)
            _fsync_dir(self._paths[member].parent)
        except OSError as exc:
            self._delete_reclaim_artifacts(member, journal=True, candidate=True)
            raise DeviceError(str(exc)) from exc

        # ``before_commit``: the full candidate is ready but no decision has
        # been recorded.  Parking, raising or exiting here leaves the original
        # tail, commits and epochs intact.
        if self._on_reclaim_checkpoint is not None:
            try:
                self._on_reclaim_checkpoint('before_commit', member)
            except Exception as exc:
                self._delete_reclaim_artifacts(member, journal=True, candidate=True)
                if isinstance(exc, OSError):
                    raise DeviceError(str(exc)) from exc
                raise DeviceError(f'reclaim checkpoint failed: {exc}') from exc

        # The checksummed journal is the durable reclaim decision.
        try:
            self._write_reclaim_journal(
                protected_len, target, n, d, tail_hasher.digest())
        except OSError as exc:
            self._delete_reclaim_artifacts(member, journal=True, candidate=True)
            raise DeviceError(str(exc)) from exc

        # ``after_commit``: the decision is durable; the shortening has not yet
        # been installed.  Any failure from here on poisons the member until a
        # reopen replays the decided shortening.
        if self._on_reclaim_checkpoint is not None:
            try:
                self._on_reclaim_checkpoint('after_commit', member)
            except Exception as exc:
                self._mark_failed((member,))
                if isinstance(exc, OSError):
                    raise DeviceError(str(exc)) from exc
                raise DeviceError(f'reclaim checkpoint failed: {exc}') from exc

        journal = {'tail_len': target,
                   'new_size': protected_len + target,
                   'digest': tail_hasher.digest()}
        try:
            self._install_reclaim_candidate(member, journal)
        except BaseException:
            self._mark_failed((member,))
            raise
        self._delete_reclaim_artifacts(member)
        q['meter'] = target
        return {'before': meter_before, 'after': target}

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
        if self._quota is not None and name == self._quota['member']:
            self._finalize_quota_member(name)
            return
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

    def _finalize_quota_member(self, name):
        """Close-time compact BLK1 tail for the fixed-prefix quota member.

        The protected prefix stays byte-for-byte at ``[0, protected_len)``;
        the history after it is replaced by the same compact chained FLSH
        encoding reclaim uses, so the image stays within the quota and the
        standalone ``Device`` reads the latest view and epoch.  The rewrite is
        streamed through the member's open descriptor and never buffers the
        protected prefix.
        """
        q = self._quota
        protected_len = q['protected_len']
        protected_epoch = q['protected_epoch']
        current_epoch = self._epoch[name]
        n = current_epoch - protected_epoch
        if n <= 0:
            target = 0
            frames = []
        else:
            zero = bytes(self._sector_size)
            prefix_view = self._prefix_view[name]
            current_view = self._stable[name]
            diff = []
            for sector in range(self._sectors):
                if current_view.get(sector, zero) != prefix_view.get(sector, zero):
                    diff.append((sector, current_view.get(sector, zero)))
            target = self._reclaim_target(n, len(diff), self._sector_size)
            frames = self._build_compact_frames(n, diff)
        image = self._files[name]
        image.flush()
        image.seek(protected_len)
        if frames:
            written = self._write_compact_tail(image, frames, protected_epoch)
            if written != target:
                raise DeviceError('quota close tail size mismatch')
        image.flush()
        os.fsync(image.fileno())
        new_size = protected_len + target
        image.truncate(new_size)
        image.flush()
        os.fsync(image.fileno())
        _fsync_dir(self._paths[name].parent)
        self._offset[name] = new_size
        # The protected boundary is fixed for the life of the quota config.
        self._prefix_len[name] = protected_len
        self._prefix_epoch[name] = protected_epoch
        q['meter'] = target

    def _prepare(self, changed, snapshots):
        digests = {}
        for name in changed:
            blocks = snapshots[name]
            epoch = self._epoch[name] + 1
            header = FRAME.pack(_GROUP_MAGIC, epoch, len(blocks))
            chain = sha256(header)
            frame_len = FRAME.size + len(blocks) * (ADDRESS.size + self._sector_size) + 32
            if self._quota is None or name != self._quota['member']:
                # Quota members keep every appended GRP1 frame until an explicit
                # reclaim rewrites the protected-prefix tail; automatic
                # snapshot compaction would defeat the quota accounting and
                # the reclaim scenario's retained frames.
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
        # An in-flight restore request has already drained with the executor:
        # abandon an undecided reception (its spools are released), then let
        # the resolver finish any durable decision before members are
        # finalized so a clean shutdown leaves no auxiliary data behind.
        if self._restore is not None:
            self._restore._abandon()
        try:
            if self._quota is not None:
                qname = self._quota['member']
                if qname in self._files:
                    # Complete a decided reclaim left by a failed after_commit
                    # callback before the close-time rewrite runs.
                    self._resolve_reclaim_decision(qname)
            self._resolve_restore()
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
