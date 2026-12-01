# Block device flush barriers

`Device` exposes async sector `write`, `read_committed`, and `flush` through futures on one device worker. A successful write future confirms staging. A successful flush future returns the durable epoch for the preceding queue prefix after appending a complete checksummed frame and calling `fsync`. Reopening reconstructs the durable view. Recovery discards an incomplete terminal frame and reports a complete checksum mismatch. The demonstration cuts a real child process after frame data reaches the file and before its checksum is written.

One owner opens each image. The request queue is bounded. Writes since the last barrier are held in memory and the image grows with every nonempty flush. This models a controlled process interruption. A complete valid frame may be recovered if the process stops after writing it but before the caller observes the future. Examples use synthetic sectors in temporary images.

## DeviceGroup: one barrier across several disks

`DeviceGroup` owns 1–8 member images and commits a chosen subset of them with a single durable group barrier. Every request carries the member names it touches; a request only waits for earlier accepted requests whose members intersect its own, so a barrier stalled on `east`/`west` never blocks independent work on `cold`. A barrier returns success only after every selected member is durable.

Each member keeps its own epoch. A non-empty barrier increments the epoch of each member that had staged writes, exactly once; members without staged writes keep their epoch and empty barriers trigger no checkpoint callback.

```python
from tempfile import TemporaryDirectory
from device import DeviceGroup, DeviceError

with TemporaryDirectory() as tmp:
    members = {
        'east': f'{tmp}/east.img',
        'west': f'{tmp}/west.img',
        'cold': f'{tmp}/cold.img',
    }
    with DeviceGroup(members, state_dir=f'{tmp}/state',
                     sectors=64, sector_size=4096) as group:
        group.write('east', 0, b'data'.ljust(4096, b'_')).result()
        group.write('west', 0, b'index'.ljust(4096, b'_')).result()

        # one durable barrier for both members; cold is untouched
        epochs = group.flush(['east', 'west']).result()
        print(epochs)                       # {'east': 1, 'west': 1}

        # one consistent committed view across members
        print(group.read_many([('east', 0), ('west', 0)]).result())

        # independent members keep being served while a barrier is stuck
        group.write('cold', 0, b'cold'.ljust(4096, b'_')).result()
        print(group.flush(['cold']).result())   # {'cold': 1}
```

### Waiting on overlapping barriers

`on_checkpoint(stage, names)` is called synchronously inside the barrier execution with the changed members sorted by name. `after_prepare` runs once every changed member has a recoverable prepared frame but before the group decision; `after_decision` runs once the whole group is durably decided, before the caller sees the result. Blocking the callback parks exactly the requests that intersect those members.

```python
prepared = Event()
release = Event()

def checkpoint(stage, names):
    if stage == 'after_prepare' and names == ('east', 'west'):
        prepared.set()
        release.wait()        # park intersecting requests only

with DeviceGroup(members, state_dir=f'{tmp}/state',
                 sectors=64, sector_size=4096,
                 on_checkpoint=checkpoint) as group:
    barrier = group.flush(['east', 'west'])
    prepared.wait()
    # ... queue more reads, writes and barriers; disjoint members still run ...
    release.set()
    barrier.result()          # durable for the whole group
```

### Pausable point-in-time backups

`begin_backup(names, *, reserve_sectors=32)` captures the committed bytes and per-member epochs of the chosen members at one position in the group request queue, ignoring writes that are only staged. The call returns a future whose result is a backup handle with public `epochs`, `sectors` and `sector_size` attributes. The capture does not advance any epoch and leaves the request queue immediately, so a slow receiver never blocks foreground requests or occupies a queue slot.

The receiver pulls sectors in batches with the synchronous `read_next(limit=32)` (1–32 tuples of `(member, sector, bytes)`), members sorted by name and sectors ascending, with unwritten sectors delivered as all-zero bytes. It may pause between any two batches; an empty tuple means every sector was delivered and the backup succeeded. At most two backups may be unfinished at once — a third whose turn reaches the front of the queue fails its future with `DeviceBusy`.

Each backup keeps its own reserve of `reserve_sectors` (0–32) slots. A slot is charged only for an undelivered sector whose snapshot value is non-zero and whose current committed value has since diverged; overwriting the same address repeatedly still costs one slot, restoring the snapshot value returns it, and snapshot-zero sectors cost nothing. If a barrier would push a backup past its reserve, that backup alone is terminated: the barrier still commits, and the next `read_next` raises `BackupOverflow` (a `DeviceError`). Because a partial backup can never be completed, every sector received so far must be discarded and the snapshot retaken.

```python
from device import BackupOverflow, DeviceError

handle = group.begin_backup(['east', 'west'], reserve_sectors=32).result()
print(handle.epochs)          # e.g. {'east': 2, 'west': 1}

received = []
try:
    while True:
        batch = handle.read_next(32)
        if not batch:
            break             # empty tuple: every sector delivered
        received.extend(batch)
except BackupOverflow:
    # The barrier committed anyway, but this point-in-time view is lost.
    # The partial bytes are mixed with nothing, yet incomplete: drop them
    # and take a fresh snapshot instead of publishing the backup.
    received = None
except DeviceError:
    # A member failed or the group closed: same rule, discard and retry
    # after reopening the group.
    received = None
else:
    assert len(received) == handle.sectors * len(handle.epochs)
    print('backup complete at', handle.epochs)
```

`close()` ends an unfinished backup early and returns its slot immediately (it is idempotent); reading from a closed handle then raises `DeviceError`. Closing the group terminates every unfinished backup without waiting for a receiver, while handles already fully delivered stay completed. Handles are valid only while the group stays open — after a process exit the caller reopens the group and takes a new snapshot.

### Errors and reopening

If persistence or a checkpoint callback raises `OSError`, the barrier future raises `DeviceError` and the selected members enter a recovery-pending state. Every later request touching those members fails with `DeviceError` until the group is reopened; requests on the remaining members keep working, and members not involved in the failed barrier are not quarantined.

Reopen with the same member names, paths, geometry and `state_dir`. Barriers whose group decision was durable are fully applied; barriers interrupted before the decision leave the previous group bytes and epochs in place. Reopening again, or issuing an empty barrier, never increments an epoch.

```python
try:
    group.flush(['east', 'west']).result()
except DeviceError:
    pass                       # east/west need a reopen; cold still works

with DeviceGroup(members, state_dir=f'{tmp}/state',
                 sectors=64, sector_size=4096) as reopened:
    print(reopened.flush(['east', 'west', 'cold']).result())
```

### Taking over existing BLK1 images

A group opens images created by the standalone `Device` when the geometry matches. Their committed `BLK1`/`FLSH` history prefix is preserved and validated with the same rules: an incomplete terminal frame is trimmed, while a complete frame that fails its checksum raises `DeviceError`. After a clean group shutdown each image is again a plain `BLK1` image, so it can be reopened with the original `Device` entry and shows the committed bytes and matching epoch.

Group decision state lives in `state_dir` (a small checksummed log plus the fixed configuration). Ordinary files there stay under 4 MiB at any time and under 64 KiB after a clean shutdown; member images need no image-sized scratch space because compaction rewrites in place from the in-memory committed state.

## Running

Python 3.9+ with the standard library.

```sh
python3 -m venv .venv
.venv/bin/python -m pip check
.venv/bin/python -B -m unittest -v
.venv/bin/python -B demo.py
```

```text
Barrier confirmed: 1
Interrupted process: 17
Committed: b'KEEP' 00000000
```
