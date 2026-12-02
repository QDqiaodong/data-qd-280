"""Helper used by the restore process-exit acceptance tests.

Invoked as ``python group_test_child_restore.py STAGE BASE SECTORS SECTOR_SIZE``.

Builds one east/west patch restore and starts its commit.  The restore
checkpoint parks at ``STAGE``; while it is parked the main thread confirms an
independent ``cold`` barrier (which must succeed because it has no member in
common with the restore), then releases the checkpoint.  The callback exits
the process with status 17 at the requested stage:

* ``after_prepare``  -- every member frame is prepared and the journal is
  durable, but the group decision is not; the old bytes and epochs must
  survive the reopen and the auxiliary data is discarded.
* ``after_decision`` -- the whole patch is irrevocably decided; reopening the
  group must complete every involved member from local data and advance each
  epoch exactly once, without any batch being re-sent.
"""
import hashlib
import os
import sys
from pathlib import Path
from threading import Event

sys.path.insert(0, str(Path(__file__).resolve().parent))
from device import DeviceGroup  # noqa: E402

STAGE = sys.argv[1]
BASE = Path(sys.argv[2])
SECTORS = int(sys.argv[3])
SECTOR_SIZE = int(sys.argv[4])
NAMES = ('east', 'west', 'cold')


def body(text):
    return text.encode().ljust(SECTOR_SIZE, b'_')[:SECTOR_SIZE]


def patch_digest(records):
    hasher = hashlib.sha256()
    for member, sector, payload in records:
        name = member.encode('ascii')
        hasher.update(bytes([len(name)]))
        hasher.update(name)
        hasher.update(sector.to_bytes(4, 'big'))
        hasher.update(payload)
    return hasher.digest()


def main():
    members = {n: BASE / (n + '.img') for n in NAMES}
    parked = Event()
    release = Event()

    def checkpoint(stage, names):
        if names == ('east', 'west') and stage == STAGE:
            parked.set()
            # Park until the main thread has confirmed the disjoint cold
            # barrier while this callback is waiting, proving the restore
            # decision holds no lock that blocks unrelated members.
            release.wait(30)
            os._exit(17)

    with DeviceGroup(members, state_dir=BASE / 'state',
                     sectors=SECTORS, sector_size=SECTOR_SIZE,
                     on_restore_checkpoint=checkpoint) as group:
        # Foreground committed value that the restore must replace.
        group.write('east', 0, body('EOLD')).result(30)
        group.write('west', 0, body('WOLD')).result(30)
        group.flush(['east', 'west']).result(30)

        records = [('east', 0, body('ENEW')), ('east', 1, body('EONE')),
                   ('west', 0, body('WNEW')), ('west', 2, bytes(SECTOR_SIZE))]
        counts = {'east': 2, 'west': 2}
        handle = group.begin_restore(counts, patch_digest(records)).result(30)
        # Stream in small batches so the spooling path is exercised.
        handle.push(records[:1])
        handle.push(records[1:3])
        handle.push(records[3:])

        # Run the commit on a worker thread; the main thread keeps driving
        # foreground traffic while its checkpoint is parked.
        commit_future = handle.commit()
        assert parked.wait(30), 'restore checkpoint never parked'
        # A disjoint member keeps being served while the restore callback is
        # parked: neither the prepare nor the decision holds a cold lock.
        group.write('cold', 0, body('CCOLD')).result(30)
        epoch = group.flush(['cold']).result(30)
        assert epoch == {'cold': 1}, epoch
        release.set()
        commit_future.result(30)
    sys.exit(0)


if __name__ == '__main__':
    main()
