"""Runnable online patch-restore example.

Shows the three things the README walkthrough describes:

* how to compute the 32-byte SHA-256 digest over the exact per-record
  byte spans the restore expects;
* how a ``RestoreConflict`` is raised without changing any committed byte
  when the foreground wrote a target address after the restore's starting
  point;
* how a failure after the durable decision is finished by reopening the
  same group, with each member advancing exactly one epoch.

Run with ``python -B restore_demo.py``.
"""
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from device import (DeviceGroup, DeviceError, RestoreConflict,
                    RestoreInvalid)

SECTORS = 16
SECTOR_SIZE = 4096


def sector(text):
    return text.encode().ljust(SECTOR_SIZE, b'_')[:SECTOR_SIZE]


def patch_digest(records):
    hasher = hashlib.sha256()
    for member, number, body in records:
        name = member.encode('ascii')
        hasher.update(bytes([len(name)]))
        hasher.update(name)
        hasher.update(number.to_bytes(4, 'big'))
        hasher.update(body)
    return hasher.digest()


def main():
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        members = {name: base / f'{name}.img'
                   for name in ('east', 'west', 'cold')}

        # 1. A clean cross-member restore, streamed in small batches.
        with DeviceGroup(members, state_dir=base / 'state',
                         sectors=SECTORS, sector_size=SECTOR_SIZE) as group:
            records = [
                ('east', 0, sector('east-data-0')),
                ('east', 1, sector('east-data-1')),
                ('west', 0, sector('west-index-0')),
                ('west', 2, bytes(SECTOR_SIZE)),       # explicit all-zero
            ]
            counts = {'east': 2, 'west': 2}
            handle = group.begin_restore(
                counts, patch_digest(records)).result(10)
            for start in range(0, len(records), 2):
                handle.push(records[start:start + 2])  # producer may pause
            print('clean restore epochs:', handle.commit().result(10))
            print('east/0 =', group.read_committed('east', 0).result(10)[:12])
            print('west/2 is all zero:',
                  group.read_committed('west', 2).result(10) == bytes(SECTOR_SIZE))

        # 2. A foreground write to a target address after the starting point
        #    forces a RestoreConflict and changes nothing.
        with DeviceGroup(members, state_dir=base / 'state',
                         sectors=SECTORS, sector_size=SECTOR_SIZE) as group:
            patch = [('east', 5, sector('patched'))]
            handle = group.begin_restore(
                {'east': 1}, patch_digest(patch)).result(10)
            group.write('east', 5, sector('foreground')).result(10)
            group.flush(['east']).result(10)
            handle.push(patch)
            try:
                handle.commit().result(10)
            except RestoreConflict:
                print('conflict refused; committed byte stays:',
                      group.read_committed('east', 5).result(10)[:10])
            handle.close()

        # 3. A tampered payload fails the digest as RestoreInvalid and never
        #    reaches a member.
        with DeviceGroup(members, state_dir=base / 'state',
                         sectors=SECTORS, sector_size=SECTOR_SIZE) as group:
            intended = [('cold', 0, sector('intended'))]
            handle = group.begin_restore(
                {'cold': 1}, patch_digest(intended)).result(10)
            handle.push([('cold', 0, sector('tampered'))])
            try:
                handle.commit().result(10)
            except RestoreInvalid:
                print('digest rejected; cold/0 stays zero:',
                      group.read_committed('cold', 0).result(10)
                      == bytes(SECTOR_SIZE))

        # 4. Simulate a post-decision interruption: the callback raises an
        #    OSError after the durable decision. Reopen finishes the patch
        #    from local data and moves each member exactly once.
        def fail_after_decision(stage, names):
            if stage == 'after_decision' and names == ('east', 'west'):
                raise OSError('simulated interruption after the decision')

        with DeviceGroup(members, state_dir=base / 'state',
                         sectors=SECTORS, sector_size=SECTOR_SIZE,
                         on_restore_checkpoint=fail_after_decision) as group:
            patch = [('east', 9, sector('decided-east')),
                     ('west', 9, sector('decided-west'))]
            handle = group.begin_restore(
                {'east': 1, 'west': 1}, patch_digest(patch)).result(10)
            handle.push(patch)
            try:
                handle.commit().result(10)
            except DeviceError:
                print('post-decision error quarantined east/west')

        with DeviceGroup(members, state_dir=base / 'state',
                         sectors=SECTORS, sector_size=SECTOR_SIZE) as reopened:
            print('reopen epochs:',
                  reopened.flush(['east', 'west', 'cold']).result(10))
            print('decided east/9 =',
                  reopened.read_committed('east', 9).result(10)[:12])
        print('demo complete')


if __name__ == '__main__':
    main()
