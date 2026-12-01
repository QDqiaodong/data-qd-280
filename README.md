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

### Mirroring one member online

`DeviceGroup(members, ..., mirror=('east', mirror_path), on_mirror_checkpoint=None)` attaches one optional local mirror to an existing member. The mirror is a fixed-size raw sector image — `sectors * sector_size` bytes, sector N at offset `N * sector_size` — created all-zero on first enable. First enable requires the mirror path to not exist yet; the path must differ from every member path and live outside `state_dir`. The configuration is recorded in the group state, so later opens must pass the same `mirror` pair (a different or missing pair is rejected). The group holds the image exclusively while open; its persistent bookkeeping (a confirmed-sector bitmap, plus a small journal for dual-copy barriers) lives in `state_dir` under the same 4 MiB running / 64 KiB clean-shutdown budgets, and no foreground write history is retained to maintain it.

`rebuild_mirror(member, *, limit=32)` confirms up to `limit` of the lowest-numbered not-yet-confirmed sectors per step and resolves to `{'copied': n, 'remaining': r}`. Steps run on the mirror's own worker — they never occupy a request queue slot and never block foreground reads, writes or barriers, even ones touching the source member — and they never advance an epoch. Only one step is in flight at a time; a concurrent call raises `DeviceBusy` synchronously. `on_mirror_checkpoint('after_capture', member, sectors)` fires after a step has captured its batch from the committed view; sectors committed differently since the capture are simply left unconfirmed for a later step, and a callback `OSError` fails only that step — already confirmed sectors stay readable and the source member is unaffected. Confirmed progress survives clean closes and process restarts.

`read_mirror(member, sector)` follows the source member's normal request order and serves the sector from the mirror image, but only while the group can confirm those bytes still equal the current committed value; otherwise the future fails with `MirrorNotReady` (a `DeviceError`) — matching file bytes alone never make a sector readable, and there is no silent fallback to the source disk. Ordinary barriers keep their existing durability promises: sectors they overwrite leave the confirmed set before the new values are published, and become readable again only after a rebuild step re-confirms them.

`flush(names, require_mirror=True)` is the critical path: when the barrier gets its turn it is admitted only if every mirror sector is confirmed current — otherwise its future fails with `MirrorNotReady` before any staging is consumed, without moving an epoch or quarantining a member (empty barriers are checked too). Once admitted, the barrier succeeds only after the physical mirror also holds this barrier's committed bytes, using the same `after_prepare`/`after_decision` interruption boundaries: an exit before the decision restores members and mirror to the pre-barrier state, an exit after the decision replays the mirror journal on reopen so the mirror lands in lockstep with the members — no manual rebuild needed for that write.

```python
from device import DeviceGroup, MirrorNotReady

with DeviceGroup(members, state_dir=f'{tmp}/state',
                 sectors=64, sector_size=4096,
                 mirror=('east', f'{tmp}/east.mirror')) as group:
    # rebuild online while ordinary traffic continues
    step = group.rebuild_mirror('east', limit=32)
    group.write('east', 3, b'data'.ljust(4096, b'_')).result()
    group.flush(['east']).result()          # ordinary barrier, same promises
    print(step.result())                    # {'copied': ..., 'remaining': ...}

    group.write('east', 0, b'key'.ljust(4096, b'_')).result()
    group.write('west', 0, b'key'.ljust(4096, b'_')).result()
    try:
        epochs = group.flush(['east', 'west'], require_mirror=True).result()
    except MirrorNotReady:
        # mirror still catching up: the staged writes are untouched, so
        # rebuild the rest and retry (or commit with an ordinary barrier)
        while group.rebuild_mirror('east').result()['remaining']:
            pass
        epochs = group.flush(['east', 'west'], require_mirror=True).result()

    # served from the mirror only while confirmed current
    try:
        data = group.read_mirror('east', 0).result()
    except MirrorNotReady:
        data = group.read_committed('east', 0).result()
```

### Tail quota and explicit reclaim

A group may reserve a fixed tail budget for **one** member with
`DeviceGroup(..., tail_quota=('east', 45056), on_reclaim_checkpoint=None)`.
`limit_bytes` is an integer from 4096 to 1 GiB; the configuration is recorded in
the group state and every later open must pass the same `tail_quota`. Quota
enablement only happens when the group state is first created, but the member
may be an existing image written by the standalone `Device`: at takeover the
valid, complete `BLK1` prefix (geometry header plus all legacy frames) becomes
the **protected prefix**. Its end offset and end epoch are persisted and stay
fixed forever; those bytes are preserved verbatim and never count against the
quota. The actual tail occupancy is the member image's logical length minus
that fixed prefix length. Members and groups without `tail_quota` keep the
original format and behaviour.

A non-empty barrier appends the usual `GRP1` prepare frame and decision
trailer to a quota member. When the barrier reaches its turn, the quota member
with staged sectors needs

```text
88 + number_of_distinct_staged_sectors * (4 + sector_size)
```

additional bytes. The check runs after the `require_mirror=True` replica
readiness verdict and **before** any staged sector is consumed or any frame is
prepared; equality with the limit is admitted. On overflow the future fails
with `TailQuotaExceeded` (a `DeviceError` subclass), the whole barrier is
refused for every selected member, and their staging, committed values, epochs
and mirror confirmation ranges are unchanged; no barrier checkpoint fires. A
quota member with no staged write adds nothing. Disjoint members and barriers
not touching the quota member follow the usual ordering rules.

`reclaim_member('east')` returns a future and runs through the group queue in
that member's request order (queue-full `DeviceBusy` and cancellation rules
apply; a member without a quota raises `ValueError` synchronously). Reclaim
uses only committed bytes and epochs; staging is left untouched and epochs do
not move. Let `n` be the current epoch minus the protected prefix's end epoch
and `d` the number of sectors whose current bytes differ from the protected
prefix's final view (unwritten sectors count as all-zero). The rewritten
`BLK1/FLSH` tail has exactly

```text
target = 44*n + (4 + sector_size) * max(n, d)      # 0 when n == 0
```

bytes: `n` chained legal frames with `max(n, d)` sector entries in total, so
continuous epochs and every diverging current byte (including a restore to
zero) survive and the standalone `Device` can read the result after a clean
close. The future resolves to `{'before': <tail bytes before>, 'after': <target>}`;
when nothing can be released (already at the compact target, or `n == 0`) it
returns the same actual occupancy twice and does not fire the reclaim
checkpoint. The rewrite is streamed and never buffers the protected prefix or
the old tail; reclaim auxiliary files live next to the member image (a
`reclaim-<member>.tail` candidate) plus a tiny checksummed
`reclaim.journal` in `state_dir`, and all of them are removed when reclaim
finishes or recovery runs. Their total logical size stays within
`protected_prefix + target_tail + 4096` bytes.

`on_reclaim_checkpoint(stage, member)` fires synchronously twice in a reclaim
that actually releases space: `before_commit` once the complete candidate is
ready but before the durable decision, and `after_commit` once the decision
journal is durable but before the future returns. The callback may wait (park
requests that overlap the member through the normal queue ordering), raise
`OSError`, or end the process. A failure or exit before the decision keeps the
original tail, commits and epochs; the future reports `DeviceError` and the
same open group can read the old values and retry the reclaim. A failure
between the durable decision and successful return (including an `OSError`
from the `after_commit` callback or a process exit there) fails the future
with `DeviceError`, poisons only that member until reopen, and leaves the
decision plus candidate behind; reopening the group completes the decided
shortening deterministically and repeatedly. Other members keep serving while
a reclaim callback is parked.

After a `TailQuotaExceeded`, the operational loop is therefore: reclaim the
member, then retry the original barrier with its staging still in place; if a
reclaim fails after its decision boundary, reopen the group with the same
configuration first. `tail_quota_demo.py` is a runnable end-to-end example of
the refusal → reclaim → retry flow, and `test_tail_quota.py` covers the
acceptance scenarios including real child-process exits at both commit
boundaries and the 4 MiB-prefix memory bound.

```python
from device import DeviceGroup, DeviceError, TailQuotaExceeded

with DeviceGroup(members, state_dir=tmp / 'state', sectors=16,
                 sector_size=4096,
                 tail_quota=('east', 45056)) as group:
    # ... stage writes and run barriers until a barrier is refused ...
    try:
        group.flush(['east', 'west']).result()
    except TailQuotaExceeded:
        # Staging, committed bytes and epochs are unchanged: reclaim east and
        # retry the SAME barrier without restaging its writes.
        print(group.reclaim_member('east').result())  # {'before': ..., 'after': ...}
        epochs = group.flush(['east', 'west']).result()

    # A before_commit OSError/exit leaves the group usable; retry reclaim in
    # the same open group.  A failure after the durable reclaim decision
    # (including an after_commit OSError) poisons the member: catch
    # DeviceError, close, and reopen with the same tail_quota configuration,
    # which completes the decided shortening before requests resume.
```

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
.venv/bin/python -B tail_quota_demo.py
```

```text
Barrier confirmed: 1
Interrupted process: 17
Committed: b'KEEP' 00000000
```
