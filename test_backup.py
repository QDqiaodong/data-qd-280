import gc
import os
import sys
import time
import tracemalloc
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from device import (Device, DeviceBusy, DeviceError, DeviceGroup,
                    BackupOverflow)

HERE = Path(__file__).resolve().parent
NAMES = ('east', 'west', 'north', 'cold')
GEOM = dict(sectors=16, sector_size=4)


def wait(predicate, message, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(message)


def make_members(base, names=('east', 'west')):
    return {name: base / (name + '.img') for name in names}


def drain(handle, limit=32):
    seen = []
    while True:
        batch = handle.read_next(limit)
        if not batch:
            return seen
        seen.extend(batch)


class BackupAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def _open(self, members=None, **overrides):
        members = members or make_members(self.base)
        opts = dict(GEOM)
        opts.update(overrides)
        return DeviceGroup(members, state_dir=self.base / 'state', **opts)

    def test_full_interleaving_scenario(self):
        members = make_members(self.base)
        prepared, release = Event(), Event()
        park = {'armed': False}

        def checkpoint(stage, names):
            # Park only the second cross-disk barrier; the seed flush runs.
            if stage == 'after_prepare' and names == ('east', 'west') \
                    and park['armed']:
                prepared.set()
                release.wait(10)

        with self._open(members, on_checkpoint=checkpoint) as group:
            # Known committed values on both members (epoch 1).
            group.write('east', 0, b'E000').result(5)
            group.write('east', 1, b'E001').result(5)
            group.write('west', 0, b'W000').result(5)
            group.write('west', 2, b'W002').result(5)
            self.assertEqual(group.flush(['east', 'west']).result(5),
                             {'east': 1, 'west': 1})

            # The next cross-disk barrier parks after prepare.
            park['armed'] = True
            group.write('east', 2, b'E002').result(5)
            group.write('west', 3, b'W003').result(5)
            stuck = group.flush(['east', 'west'])
            wait(prepared.is_set, 'barrier never parked')

            # An ordinary east write and two reserve-1 backups queue behind
            # the parked barrier; neither handle exists yet.
            staged = group.write('east', 0, b'STAG')
            first = group.begin_backup(['east', 'west'], reserve_sectors=1)
            second = group.begin_backup(['west', 'east'], reserve_sectors=1)
            self.assertFalse(staged.done())
            self.assertFalse(first.done())
            self.assertFalse(second.done())

            release.set()
            self.assertEqual(stuck.result(5), {'east': 2, 'west': 2})
            h1 = first.result(5)
            h2 = second.result(5)
            self.assertIsNone(staged.result(5))

            # Both snapshots registered the barrier epoch; begin_backup does
            # not advance epochs itself.
            self.assertEqual(h1.epochs, {'east': 2, 'west': 2})
            self.assertEqual(h2.epochs, {'east': 2, 'west': 2})
            # The ordinary write is staged, not committed.
            self.assertEqual(group.read_committed('east', 0).result(5),
                             b'E000')

            # First receiver takes the two east sectors the next barrier will
            # cover; the second receiver never pulls.
            batch = h1.read_next(2)
            self.assertEqual(batch, (('east', 0, b'E000'),
                                     ('east', 1, b'E001')))

            # Barrier over both east sectors and one west sector.
            group.write('east', 0, b'NE00').result(5)
            group.write('east', 1, b'NE01').result(5)
            group.write('west', 0, b'NW00').result(5)
            self.assertEqual(group.flush(['east', 'west']).result(5),
                             {'east': 3, 'west': 3})
            self.assertEqual(
                group.read_many([('east', 0), ('east', 1),
                                 ('west', 0)]).result(5),
                (b'NE00', b'NE01', b'NW00'))

            # Second backup (nothing delivered) needed three slots, had one.
            with self.assertRaises(BackupOverflow):
                h2.read_next()
            self.assertTrue(issubclass(BackupOverflow, DeviceError))
            # The failure is sticky.
            with self.assertRaises(BackupOverflow):
                h2.read_next(8)
            # Its slot came back immediately; another backup is accepted.
            replacement = group.begin_backup(['east'], reserve_sectors=1)
            replacement.result(5).close()

            # Rewrite the retained west sector again and also change a sector
            # whose snapshot is all zero: still only one reserve slot used.
            group.write('west', 0, b'NW01').result(5)
            group.write('east', 7, b'ZERO').result(5)
            group.flush(['east', 'west']).result(5)

            # First backup still delivers every original snapshot byte.
            delivered = batch + tuple(drain(h1))
            self.assertEqual(len(delivered), 2 * 16)
            values = {(m, s): body for m, s, body in delivered}
            # Members ascending, sectors ascending within a member.
            keys = [(m, s) for m, s, _ in delivered]
            self.assertEqual(keys,
                             [('east', s) for s in range(16)]
                             + [('west', s) for s in range(16)])
            self.assertEqual(values[('east', 0)], b'E000')   # staged write invisible
            self.assertEqual(values[('east', 1)], b'E001')
            self.assertEqual(values[('east', 2)], b'E002')
            self.assertEqual(values[('east', 7)], bytes(4))  # zero snapshot
            self.assertEqual(values[('west', 0)], b'W000')   # old payload kept
            self.assertEqual(values[('west', 2)], b'W002')
            self.assertEqual(values[('west', 3)], b'W003')
            self.assertEqual(values[('west', 7)], bytes(4))
            # Completion flag: further pulls are empty forever.
            self.assertEqual(h1.read_next(), ())
            self.assertEqual(h1.read_next(32), ())
            h1.close()
            h1.close()

            # A fresh reserve-1 backup: fill the quota, then in one barrier
            # restore that address to its snapshot value while changing
            # another undelivered non-zero sector.
            h3 = group.begin_backup(['east', 'west'],
                                    reserve_sectors=1).result(5)
            group.write('east', 2, b'X002').result(5)
            group.flush(['east']).result(5)
            group.write('east', 2, b'E002').result(5)   # restore
            group.write('west', 2, b'XW02').result(5)   # new divergence
            group.flush(['east', 'west']).result(5)
            restored = drain(h3)
            self.assertEqual(len(restored), 2 * 16)
            snap = {(m, s): body for m, s, body in restored}
            self.assertEqual(snap[('east', 2)], b'E002')
            self.assertEqual(snap[('west', 2)], b'W002')
            self.assertEqual(h3.read_next(), ())

    def test_backup_slot_cap_and_release(self):
        with self._open() as group:
            h1 = group.begin_backup(['east']).result(5)
            h2 = group.begin_backup(['west']).result(5)
            third = group.begin_backup(['east'])
            with self.assertRaises(DeviceBusy):
                third.result(5)

            # Releasing via explicit close frees a slot.
            h1.close()
            h1.close()
            h3 = group.begin_backup(['east']).result(5)
            with self.assertRaises(DeviceError):
                h1.read_next()       # closed before completion

            # Draining to completion frees the other slot.
            self.assertEqual(len(drain(h2, limit=4)), 16)
            self.assertEqual(h2.read_next(), ())
            h4 = group.begin_backup(['west']).result(5)

            # All four slots cycled; only h3/h4 remain unfinished.
            with self.assertRaises(DeviceBusy):
                group.begin_backup(['east', 'west']).result(5)
            h3.close()
            h4.close()

    def test_checkpoint_failure_scopes_backup_termination(self):
        members = make_members(self.base, ('east', 'north', 'west'))
        state = {'armed': False}

        def checkpoint(stage, names):
            if state['armed'] and stage == 'after_prepare':
                raise OSError('simulated checkpoint failure')

        with self._open(members, on_checkpoint=checkpoint) as group:
            group.write('east', 0, b'E000').result(5)
            group.write('north', 0, b'N000').result(5)
            group.write('west', 0, b'W000').result(5)
            group.flush(['east', 'north', 'west']).result(5)

            affected = group.begin_backup(['east', 'north']).result(5)
            healthy = group.begin_backup(['west']).result(5)

            state['armed'] = True
            group.write('east', 1, b'E001').result(5)
            group.write('north', 1, b'N001').result(5)
            with self.assertRaises(DeviceError):
                group.flush(['east', 'north']).result(5)

            # Backup containing a failed member is dead; the disjoint west
            # backup keeps serving its snapshot.
            with self.assertRaises(DeviceError):
                affected.read_next()
            west_only = drain(healthy)
            self.assertEqual(west_only[0], ('west', 0, b'W000'))
            self.assertEqual(west_only[1], ('west', 1, bytes(4)))

            # Foreground on the healthy member still works; failed ones do not.
            self.assertEqual(group.flush(['west']).result(5), {'west': 1})
            with self.assertRaises(DeviceError):
                group.read_committed('east', 0).result(5)
            with self.assertRaises(DeviceError):
                group.begin_backup(['east']).result(5)
            # A fresh backup limited to the healthy member is allowed.
            fresh = group.begin_backup(['west']).result(5)
            fresh.close()

        # Reopen keeps the durable prefix; the failed barrier never decided.
        with self._open(members) as group:
            self.assertEqual(group.read_committed('east', 0).result(5),
                             b'E000')
            self.assertEqual(group.read_committed('north', 0).result(5),
                             b'N000')
            self.assertEqual(group.read_committed('east', 1).result(5),
                             bytes(4))
            self.assertEqual(group.read_committed('north', 1).result(5),
                             bytes(4))
            self.assertEqual(group.flush(['east', 'north']).result(5),
                             {'east': 1, 'north': 1})

    def test_group_close_terminates_unfinished_and_keeps_completed(self):
        with self._open() as group:
            unfinished = group.begin_backup(['east']).result(5)
            finished = group.begin_backup(['west']).result(5)
            drain(finished)
            self.assertEqual(finished.read_next(), ())
        with self.assertRaises(DeviceError):
            unfinished.read_next()
        # The completed handle stays completed.
        self.assertEqual(finished.read_next(), ())

    def test_reserve_zero_overflows_on_first_divergence(self):
        with self._open() as group:
            group.write('east', 0, b'E000').result(5)
            group.flush(['east']).result(5)
            handle = group.begin_backup(['east'], reserve_sectors=0).result(5)
            group.write('east', 0, b'E001').result(5)
            group.flush(['east']).result(5)
            with self.assertRaises(BackupOverflow):
                handle.read_next()
            # A zero-snapshot change never charges the reserve.
            handle2 = group.begin_backup(['east'],
                                         reserve_sectors=0).result(5)
            group.write('east', 5, b'ZZZZ').result(5)
            group.flush(['east']).result(5)
            data = drain(handle2)
            self.assertEqual(data[5], ('east', 5, bytes(4)))

    def test_zero_snapshot_and_repeated_overwrite_share_one_slot(self):
        with self._open() as group:
            group.write('west', 0, b'W000').result(5)
            group.flush(['west']).result(5)
            handle = group.begin_backup(['west'], reserve_sectors=1).result(5)
            # Repeated overwrites of one address, plus zero-snapshot churn.
            for body in (b'W001', b'W002', b'W003'):
                group.write('west', 0, body).result(5)
            for sector in (1, 2, 3):
                group.write('west', sector, b'Z%03d' % sector).result(5)
            group.flush(['west']).result(5)
            delivered = drain(handle)
            self.assertEqual(delivered[0], ('west', 0, b'W000'))
            for sector in (1, 2, 3):
                self.assertEqual(delivered[sector],
                                 ('west', sector, bytes(4)))

    def test_snapshot_ignores_staged_uncommitted_writes(self):
        with self._open() as group:
            group.write('east', 0, b'OLD0').result(5)
            group.flush(['east']).result(5)
            group.write('east', 0, b'NEW0').result(5)   # staged only
            handle = group.begin_backup(['east']).result(5)
            batch = handle.read_next(1)
            self.assertEqual(batch, (('east', 0, b'OLD0'),))
            drain(handle)

    def test_pulls_hold_no_queue_slots(self):
        with self._open(queue_limit=1) as group:
            group.write('east', 0, b'E000').result(5)
            group.flush(['east']).result(5)
            handle = group.begin_backup(['east', 'west']).result(5)
            # A slow receiver must not block the single-slot request queue.
            handle.read_next(1)
            group.write('west', 0, b'W000').result(5)
            self.assertEqual(group.flush(['west']).result(5), {'west': 1})
            group.read_committed('east', 0).result(5)
            drain(handle)

    def test_epochs_mapping_is_independent(self):
        with self._open() as group:
            group.write('east', 0, b'E000').result(5)
            group.flush(['east']).result(5)
            handle = group.begin_backup(['east', 'west']).result(5)
            self.assertEqual(handle.epochs, {'east': 1, 'west': 0})
            handle.epochs['east'] = 999
            again = group.begin_backup(['east']).result(5)
            self.assertEqual(again.epochs['east'], 1)
            handle.close()
            again.close()

    def test_argument_validation(self):
        with self._open() as group:
            with self.assertRaises(ValueError):
                group.begin_backup([])
            with self.assertRaises(ValueError):
                group.begin_backup(['east', 'east'])
            with self.assertRaises(ValueError):
                group.begin_backup(['nope'])
            with self.assertRaises(ValueError):
                group.begin_backup(['east'], reserve_sectors=-1)
            with self.assertRaises(ValueError):
                group.begin_backup(['east'], reserve_sectors=33)
            with self.assertRaises(ValueError):
                group.begin_backup(['east'], reserve_sectors=1.0)
            with self.assertRaises(ValueError):
                group.begin_backup(['east'], reserve_sectors=True)
            handle = group.begin_backup(['east']).result(5)
            for bad in (0, 33, '4', 1.5, False, True):
                with self.assertRaises(ValueError):
                    handle.read_next(bad)
            handle.close()

    def test_dense_legacy_snapshot_respects_memory_bound(self):
        sectors, sector_size = 32768, 64
        members = make_members(self.base)
        for name, path in members.items():
            with Device(path, sectors=sectors,
                        sector_size=sector_size) as device:
                for sector in range(sectors):
                    device.write(sector, sector.to_bytes(sector_size, 'big')
                                 ).result(30)
                self.assertEqual(device.flush().result(30), 1)

        group = self._open(members, sectors=sectors,
                           sector_size=sector_size)
        self.addCleanup(group.close)
        gc.collect()
        tracemalloc.start(25)
        try:
            current, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            handle = group.begin_backup(['east', 'west'],
                                        reserve_sectors=32).result(30)
            _, peak = tracemalloc.get_traced_memory()
            self.assertLessEqual(peak - current, 512 * 1024)
        finally:
            tracemalloc.stop()

        first = handle.read_next(32)
        self.assertEqual(len(first), 32)
        self.assertEqual(first[0],
                         ('east', 0, (0).to_bytes(sector_size, 'big')))
        self.assertEqual(first[31],
                         ('east', 31, (31).to_bytes(sector_size, 'big')))
        # Delivery only stages one batch at a time; finish and spot check.
        rest = drain(handle)
        total = first + tuple(rest)
        self.assertEqual(len(total), 2 * sectors)
        self.assertEqual(total[sectors],
                         ('west', 0, (0).to_bytes(sector_size, 'big')))
        self.assertEqual(total[-1],
                         ('west', sectors - 1,
                          (sectors - 1).to_bytes(sector_size, 'big')))
        self.assertEqual(handle.read_next(), ())


if __name__ == '__main__':
    unittest.main()
