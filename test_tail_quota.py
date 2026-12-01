"""Acceptance and regression tests for the optional member tail quota and
explicit space reclaim (``tail_quota`` / ``reclaim_member``).

The scenarios mirror the task acceptance:

* the canonical 16-sector / 4096-byte / 45056-byte pressure with the exact
  41440 -> 20720 reclaim accounting;
* parked before_commit reclaim ordering, disjoint cold progress and a
  pre-reclaim backup delivering its old slice;
* real child-process exits at the reclaim commit boundaries with reopen
  recovery and repeated-reopen stability;
* a before_commit OSError retried inside the same open group;
* the 4 MiB protected-prefix memory and auxiliary-file bounds.
"""
import gc
import os
import subprocess
import sys
import time
import tracemalloc
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from device import (Device, DeviceBusy, DeviceError, DeviceGroup,
                    TailQuotaExceeded)

HERE = Path(__file__).resolve().parent
CHILD_TAIL = HERE / 'group_test_child_tail.py'
SS = 4096
SECTORS = 16
QUOTA = 45056
CANON_BEFORE = 41440
CANON_AFTER = 20720
# Real bytes of five retained two-sector GRP1 prepare+trailer pairs.
REAL_FIVE_TAIL = 5 * (84 + 2 * (4 + SS))


def wait(predicate, message, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(message)


def sector(text, size=SS):
    return text.encode().ljust(size, b'_')[:size]


def seed_east_prefix(base, *, body=b'EASTSEED'):
    """Create the fixed protected BLK1 prefix with the legacy Device entry."""
    east = base / 'east.img'
    with Device(east, sectors=SECTORS, sector_size=SS) as dev:
        dev.write(0, body.ljust(SS, b'_')).result(10)
        assert dev.flush().result(10) == 1
    return east, east.stat().st_size


def state_bytes(state_dir):
    total = 0
    for root, _dirs, files in os.walk(state_dir):
        for name in files:
            total += (Path(root) / name).stat().st_size
    return total


def tail_aux_files(base):
    found = []
    for root, _dirs, files in os.walk(base):
        for name in files:
            if name.startswith('reclaim-') or name.startswith('reclaim.journal'):
                path = Path(root) / name
                found.append((path, path.stat().st_size))
    return found


class TailQuotaConstructionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.members = {n: self.base / (n + '.img') for n in ('east', 'west')}

    def _open(self, **overrides):
        opts = dict(state_dir=self.base / 'state', sectors=8, sector_size=4)
        opts.update(overrides)
        return DeviceGroup(self.members, **opts)

    def test_tail_quota_argument_validation(self):
        with self.assertRaises(ValueError):
            self._open(tail_quota='east')
        with self.assertRaises(ValueError):
            self._open(tail_quota=('nope', 4096))
        with self.assertRaises(ValueError):
            self._open(tail_quota=('east', 4095))
        with self.assertRaises(ValueError):
            self._open(tail_quota=('east', 1024 * 1024 * 1024 + 1))
        with self.assertRaises(ValueError):
            self._open(tail_quota=('east', 1.0))
        with self.assertRaises(ValueError):
            self._open(tail_quota=('east', True))
        with self.assertRaises(ValueError):
            self._open(on_reclaim_checkpoint=1)

    def test_reclaim_requires_a_quota_member(self):
        with self._open() as group:
            with self.assertRaises(ValueError):
                group.reclaim_member('east')
            with self.assertRaises(ValueError):
                group.reclaim_member('nope')
        quota_state = self.base / 'state-quota'
        with DeviceGroup(self.members, state_dir=quota_state,
                         sectors=8, sector_size=4,
                         tail_quota=('east', 4096)) as group:
            with self.assertRaises(ValueError):
                group.reclaim_member('west')
            # The quota member itself is accepted and resolves (fresh image,
            # zero group epochs -> nothing to reclaim).
            self.assertEqual(group.reclaim_member('east').result(5),
                             {'before': 0, 'after': 0})

    def test_quota_config_is_persisted_and_checked_on_reopen(self):
        opts = dict(sectors=8, sector_size=4, tail_quota=('east', 8192))
        with self._open(**opts) as group:
            group.write('east', 0, b'AAAA').result(5)
            group.flush(['east']).result(5)
        with self._open(**opts) as group:
            self.assertEqual(group.read_committed('east', 0).result(5), b'AAAA')
        with self.assertRaises(DeviceError):
            self._open(tail_quota=('east', 16384))
        with self.assertRaises(DeviceError):
            self._open()
        with self.assertRaises(DeviceError):
            self._open(tail_quota=('west', 8192))

    def test_queue_full_and_cancellation_rules_apply_to_reclaim(self):
        # A parked reclaim occupies its queue slot; with queue_limit=1 a second
        # request is rejected synchronously with DeviceBusy.
        parked, release = Event(), Event()

        def cb(stage, member):
            if stage == 'before_commit':
                parked.set()
                release.wait(10)

        with self._open(queue_limit=1, tail_quota=('east', 45056),
                        on_reclaim_checkpoint=cb) as group:
            # Give the member some history so a real release happens.
            group.write('east', 0, b'AAAA').result(5)
            group.flush(['east']).result(5)
            reclaim = group.reclaim_member('east')
            wait(parked.is_set, 'reclaim never parked')
            with self.assertRaises(DeviceBusy):
                group.read_committed('east', 0)
            release.set()
            self.assertEqual(reclaim.result(5)['after'], 52)


class TailQuotaAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_exact_limit_is_admitted_and_refusal_consumes_nothing(self):
        ss = 4096
        east = self.base / 'east.img'
        need = 88 + 1 * (4 + ss)          # 4188, the one-sector append cost
        with DeviceGroup({'east': east}, state_dir=self.base / 'state',
                         sectors=16, sector_size=ss,
                         tail_quota=('east', need)) as group:
            group.write('east', 0, sector('A')).result(5)
            # meter 0 + need == limit: exactly at the quota is admitted.
            self.assertEqual(group.flush(['east']).result(5), {'east': 1})
            group.write('east', 0, sector('B'))
            with self.assertRaises(TailQuotaExceeded):
                group.flush(['east']).result(5)
            # Refusal consumed no staging and moved no epoch: the committed
            # value stays A and B remains staged.
            self.assertEqual(group.read_committed('east', 0).result(5),
                             sector('A'))
            # Reclaim reports the contract occupancy before and the exact
            # compact FLSH target afterwards (n=1, d=1 -> 44 + 4100).
            rec = group.reclaim_member('east').result(5)
            self.assertEqual(rec, {'before': need, 'after': 44 + (4 + ss)})
            # A second reclaim has nothing to release and skips the callback.
            calls = []
            group._on_reclaim_checkpoint = lambda stage, member: calls.append(stage)
            self.assertEqual(group.reclaim_member('east').result(5),
                             {'before': 44 + (4 + ss),
                              'after': 44 + (4 + ss)})
            self.assertEqual(calls, [])

    def test_quota_check_runs_after_mirror_readiness_and_keeps_confirmation(self):
        ss = 4096
        east = self.base / 'east.img'
        mirror = self.base / 'east.mirror'
        # Seed one committed sector and fully rebuild the mirror.
        with Device(east, sectors=SECTORS, sector_size=ss) as dev:
            dev.write(0, sector('MIRROR-SEED')).result(10)
            dev.flush().result(10)
        opts = dict(sectors=SECTORS, sector_size=ss,
                    mirror=('east', mirror), tail_quota=('east', QUOTA))
        with DeviceGroup({'east': east}, state_dir=self.base / 'state',
                         **opts) as group:
            while group.rebuild_mirror('east', limit=4).result(10)['remaining']:
                pass
            self.assertEqual(group.read_mirror('east', 0).result(5),
                             sector('MIRROR-SEED'))
            self.assertEqual(group.read_mirror('east', 1).result(5),
                             bytes(ss))
            # Fill the tail with five two-sector ordinary barriers; these
            # evict the two hot sectors from the mirror confirmation set.
            for i in range(5):
                group.write('east', 0, sector(f'E{i}0'))
                group.write('east', 1, sector(f'E{i}1'))
                group.flush(['east']).result(10)
            # Rebuild so the whole replica is ready again at the round-5 view.
            while group.rebuild_mirror('east', limit=4).result(10)['remaining']:
                pass
            self.assertEqual(group.read_mirror('east', 0).result(5),
                             sector('E40'))
            self.assertEqual(group.read_mirror('east', 1).result(5),
                             sector('E41'))
            # Two more hot values would exceed the quota; require_mirror passes
            # readiness first, then the quota refusal must leave the confirmed
            # mirror set and mirror bytes untouched.
            group.write('east', 0, sector('NEW0'))
            group.write('east', 1, sector('NEW1'))
            with self.assertRaises(TailQuotaExceeded):
                group.flush(['east'], require_mirror=True).result(10)
            self.assertEqual(group.read_mirror('east', 0).result(10),
                             sector('E40'))
            self.assertEqual(group.read_mirror('east', 1).result(10),
                             sector('E41'))
            # Reclaim frees space; the dual-copy barrier then commits and the
            # mirror follows the new committed bytes in lockstep.
            group.reclaim_member('east').result(10)
            epochs = group.flush(['east'], require_mirror=True).result(10)
            self.assertEqual(epochs, {'east': 7})
            self.assertEqual(group.read_mirror('east', 0).result(10),
                             sector('NEW0'))
            self.assertEqual(group.read_mirror('east', 1).result(10),
                             sector('NEW1'))


class TailQuotaAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_canonical_pressure_reclaim_retry_and_legacy_read(self):
        east, prefix_len = seed_east_prefix(self.base)
        prefix_bytes = east.read_bytes()[:prefix_len]
        west = self.base / 'west.img'
        cold = self.base / 'cold.img'
        members = {'east': east, 'west': west, 'cold': cold}

        records = []
        parked = Event()
        release = Event()
        barrier_calls = []

        def reclaim_checkpoint(stage, member):
            records.append((stage, member))
            if stage == 'before_commit':
                parked.set()
                release.wait(10)

        def group_checkpoint(stage, names):
            barrier_calls.append((stage, names))

        with DeviceGroup(members, state_dir=self.base / 'state',
                         sectors=SECTORS, sector_size=SS,
                         tail_quota=('east', QUOTA),
                         on_reclaim_checkpoint=reclaim_checkpoint,
                         on_checkpoint=group_checkpoint) as group:
            for i in range(5):
                group.write('east', 0, sector(f'E{i}0'))
                group.write('east', 1, sector(f'E{i}1'))
                self.assertEqual(group.flush(['east']).result(10),
                                 {'east': i + 2})

            # A multi-disk backup established before reclaim keeps the old
            # point-in-time slice even after reclaim and the retry barrier.
            handle = group.begin_backup(['east', 'west'],
                                        reserve_sectors=32).result(10)
            self.assertEqual(handle.epochs, {'east': 6, 'west': 0})

            # Stage the rejected cross-disk barrier: east two new values and
            # west one new value.
            group.write('east', 0, sector('EAST-NEW-0'))
            group.write('east', 1, sector('EAST-NEW-1'))
            group.write('west', 0, sector('WEST-NEW-0'))
            calls_before = len(barrier_calls)
            size_before_reject = east.stat().st_size
            with self.assertRaises(TailQuotaExceeded):
                group.flush(['east', 'west']).result(10)
            # Rejection persisted nothing and ran no barrier checkpoint.
            self.assertEqual(east.stat().st_size, size_before_reject)
            self.assertEqual(len(barrier_calls), calls_before)
            self.assertTrue(issubclass(TailQuotaExceeded, DeviceError))
            # Staging and committed round-5 values are untouched.
            self.assertEqual(group.read_committed('east', 0).result(10),
                             sector('E40'))
            self.assertEqual(group.read_committed('east', 1).result(10),
                             sector('E41'))
            # An empty cold barrier keeps serving.
            self.assertEqual(group.flush(['cold']).result(10), {'cold': 0})

            # Park reclaim at before_commit; the east read queued behind it
            # waits while the disjoint cold member commits one barrier.
            reclaim = group.reclaim_member('east')
            wait(parked.is_set, 'reclaim never reached before_commit')
            queued_read = group.read_committed('east', 0)
            self.assertFalse(queued_read.done())
            group.write('cold', 0, sector('COLD-COMMIT'))
            self.assertEqual(group.flush(['cold']).result(10), {'cold': 1})
            self.assertFalse(reclaim.done())
            release.set()

            result = reclaim.result(10)
            self.assertEqual(result, {'before': CANON_BEFORE,
                                      'after': CANON_AFTER})
            self.assertEqual(records,
                             [('before_commit', 'east'),
                              ('after_commit', 'east')])
            # File length corresponds exactly to the target tail and the
            # protected prefix is byte-for-byte unchanged.
            self.assertEqual(east.stat().st_size - prefix_len, CANON_AFTER)
            self.assertEqual(east.read_bytes()[:prefix_len], prefix_bytes)
            # The queued read now observes the pre-reclaim committed view.
            self.assertEqual(queued_read.result(10), sector('E40'))

            # The pre-reclaim backup still delivers the old slice.
            seen = {}
            while True:
                batch = handle.read_next(32)
                if not batch:
                    break
                for member, sec, body in batch:
                    seen[(member, sec)] = body
            self.assertEqual(len(seen), 2 * SECTORS)
            self.assertEqual(seen[('east', 0)], sector('E40'))
            self.assertEqual(seen[('east', 1)], sector('E41'))
            self.assertEqual(seen[('west', 0)], bytes(SS))
            handle.close()

            # Retry the original cross-disk barrier without restaging.
            epochs = group.flush(['east', 'west']).result(10)
            self.assertEqual(epochs, {'east': 7, 'west': 1})
            self.assertEqual(group.read_committed('east', 0).result(10),
                             sector('EAST-NEW-0'))
            self.assertEqual(group.read_committed('east', 1).result(10),
                             sector('EAST-NEW-1'))
            self.assertEqual(group.read_committed('west', 0).result(10),
                             sector('WEST-NEW-0'))
            self.assertEqual(group.read_committed('cold', 0).result(10),
                             sector('COLD-COMMIT'))

        # Clean shutdown leaves plain BLK1 images readable by the old Device
        # entry with the latest bytes and the real epochs.
        with Device(east, sectors=SECTORS, sector_size=SS) as dev:
            self.assertEqual(dev.read_committed(0).result(10),
                             sector('EAST-NEW-0'))
            self.assertEqual(dev.read_committed(1).result(10),
                             sector('EAST-NEW-1'))
            self.assertEqual(dev.flush().result(10), 7)
        with Device(west, sectors=SECTORS, sector_size=SS) as dev:
            self.assertEqual(dev.read_committed(0).result(10),
                             sector('WEST-NEW-0'))
            self.assertEqual(dev.flush().result(10), 1)
        with Device(cold, sectors=SECTORS, sector_size=SS) as dev:
            self.assertEqual(dev.read_committed(0).result(10),
                             sector('COLD-COMMIT'))
            self.assertEqual(dev.flush().result(10), 1)
        self.assertLessEqual(state_bytes(self.base / 'state'), 64 * 1024)
        self.assertEqual(tail_aux_files(self.base), [])

        # Reopening the quota group after the clean close keeps the fixed
        # boundary and the committed view.
        with DeviceGroup(members, state_dir=self.base / 'state',
                         sectors=SECTORS, sector_size=SS,
                         tail_quota=('east', QUOTA)) as reopened:
            self.assertEqual(
                reopened.read_many([('east', 0), ('east', 1),
                                    ('west', 0), ('cold', 0)]).result(10),
                (sector('EAST-NEW-0'), sector('EAST-NEW-1'),
                 sector('WEST-NEW-0'), sector('COLD-COMMIT')))
            self.assertEqual(
                reopened.flush(['east', 'west', 'cold']).result(10),
                {'east': 7, 'west': 1, 'cold': 1})
            # A further reclaim finds the compact close tail already minimal.
            again = reopened.reclaim_member('east').result(10)
            self.assertEqual(again['before'], again['after'])

    def test_before_commit_oserror_allows_same_group_retry(self):
        east, prefix_len = seed_east_prefix(self.base)
        state = {'fail': True, 'calls': []}

        def cb(stage, member):
            state['calls'].append(stage)
            if stage == 'before_commit' and state['fail']:
                state['fail'] = False
                raise OSError('simulated before_commit failure')

        with DeviceGroup({'east': east}, state_dir=self.base / 'state',
                         sectors=SECTORS, sector_size=SS,
                         tail_quota=('east', QUOTA),
                         on_reclaim_checkpoint=cb) as group:
            for i in range(5):
                group.write('east', 0, sector(f'E{i}0'))
                group.write('east', 1, sector(f'E{i}1'))
                group.flush(['east']).result(10)
            failed = group.reclaim_member('east')
            with self.assertRaises(DeviceError):
                failed.result(10)
            # The member stays accessible with the old committed values.
            self.assertEqual(group.read_committed('east', 0).result(10),
                             sector('E40'))
            self.assertEqual(group.read_committed('east', 1).result(10),
                             sector('E41'))
            # The interrupted candidate was released; redo the reclaim.
            self.assertEqual(tail_aux_files(self.base), [])
            result = group.reclaim_member('east').result(10)
            self.assertEqual(result, {'before': CANON_BEFORE,
                                      'after': CANON_AFTER})
            self.assertEqual(east.stat().st_size - prefix_len, CANON_AFTER)
        with Device(east, sectors=SECTORS, sector_size=SS) as dev:
            self.assertEqual(dev.flush().result(10), 6)

    def test_large_protected_prefix_memory_and_aux_bounds(self):
        east = self.base / 'big.img'
        # A >4 MiB protected prefix built from many legacy frames over the
        # 16-sector / 4096 geometry (the same hot addresses repeat).
        with Device(east, sectors=SECTORS, sector_size=SS) as dev:
            for frame in range(70):
                for sec in range(SECTORS):
                    dev.write(sec,
                              f'P{frame:03d}-{sec:02d}'.encode()
                              .ljust(SS, b'_')).result(30)
                dev.flush().result(30)
        protected_len = east.stat().st_size
        self.assertGreaterEqual(protected_len, 4 * 1024 * 1024)

        group = DeviceGroup({'east': east}, state_dir=self.base / 'state',
                            sectors=SECTORS, sector_size=SS,
                            tail_quota=('east', 64 * 1024 * 1024))
        self.addCleanup(group.close)
        group.write('east', 0, sector('BIG-NEW-0')).result(10)
        group.write('east', 1, sector('BIG-NEW-1')).result(10)
        group.flush(['east']).result(10)

        gc.collect()
        tracemalloc.start(25)
        try:
            current, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            result = group.reclaim_member('east').result(30)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        # n=1, d=2 -> target 44 + 4100*2 = 8244; meter charged 88+2*4100.
        self.assertEqual(result, {'before': 8288, 'after': 8244})
        self.assertLessEqual(peak - current, 1024 * 1024)
        self.assertEqual(east.stat().st_size, protected_len + 8244)
        self.assertEqual(tail_aux_files(self.base), [])

        # Add one more barrier so the next reclaim has real work: the epoch
        # gap is now n=2 with the same two diverging sectors (d=2), so the
        # compact target is 44*2 + 4100*max(2, 2) = 8288.
        group.write('east', 0, sector('BIG-NEW-2')).result(10)
        group.write('east', 1, sector('BIG-NEW-3')).result(10)
        group.flush(['east']).result(10)

        # The auxiliary footprint at the before_commit candidate stage is
        # bounded by protected prefix + target tail + 4096 regardless of the
        # old tail length.
        parked = Event()
        release = Event()
        aux_peak = {}

        def cb(stage, member):
            if stage == 'before_commit':
                total = sum(size for _p, size in tail_aux_files(self.base))
                aux_peak['bytes'] = total
                parked.set()
                release.wait(10)

        group._on_reclaim_checkpoint = cb
        second = group.reclaim_member('east')
        wait(parked.is_set, 'large-prefix reclaim never parked')
        # At before_commit only the complete candidate tail exists.
        self.assertEqual(aux_peak['bytes'], 8288)
        self.assertLessEqual(aux_peak['bytes'],
                             protected_len + 8288 + 4096)
        release.set()
        second_result = second.result(30)
        self.assertEqual(second_result['after'], 8288)
        self.assertEqual(east.stat().st_size, protected_len + 8288)
        self.assertEqual(tail_aux_files(self.base), [])


class TailQuotaProcessExitTests(unittest.TestCase):
    def _run_child(self, base, stage):
        result = subprocess.run(
            [sys.executable, '-I', str(CHILD_TAIL), stage, str(base),
             str(SECTORS), str(SS)],
            timeout=60, check=False, capture_output=True, text=True)
        self.assertEqual(result.returncode, 17, result.stderr)

    def _open(self, base):
        members = {'east': base / 'east.img',
                   'west': base / 'west.img',
                   'cold': base / 'cold.img'}
        return DeviceGroup(members, state_dir=base / 'state',
                            sectors=SECTORS, sector_size=SS,
                            tail_quota=('east', QUOTA))

    def test_exit_at_before_commit_preserves_occupancy_and_needs_reclaim(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            east, prefix_len = seed_east_prefix(base)
            prefix_bytes = east.read_bytes()[:prefix_len]
            self._run_child(base, 'before_commit')
            # The undecided candidate is on disk but the main tail is intact.
            self.assertEqual(east.stat().st_size - prefix_len, REAL_FIVE_TAIL)
            self.assertTrue(any(p.name == 'reclaim-east.tail'
                                 for p, _ in tail_aux_files(base)))
            self.assertFalse((base / 'state' / 'reclaim.journal').exists())

            with self._open(base) as group:
                # Recovery discards the uncommitted candidate and keeps the
                # original occupancy, values and epoch.
                self.assertEqual(east.stat().st_size - prefix_len, REAL_FIVE_TAIL)
                self.assertEqual(tail_aux_files(base), [])
                values = group.read_many(
                    [('east', 0), ('east', 1), ('cold', 0)]).result(10)
                self.assertEqual(values[0], sector('E404'))
                self.assertEqual(values[1], sector('E414'))
                self.assertEqual(values[2], sector('CCOLD0'))
                self.assertEqual(
                    group.flush(['east', 'west', 'cold']).result(10),
                    {'east': 6, 'west': 0, 'cold': 1})

                # A same-size barrier is still refused by the quota.
                group.write('east', 0, sector('CRASH-X0'))
                group.write('east', 1, sector('CRASH-X1'))
                with self.assertRaises(TailQuotaExceeded):
                    group.flush(['east']).result(10)
                self.assertEqual(group.read_committed('east', 0).result(10),
                                 sector('E404'))
                # Explicit reclaim releases the space; the staged writes retry.
                rec = group.reclaim_member('east').result(10)
                self.assertEqual(rec['after'], CANON_AFTER)
                self.assertEqual(east.stat().st_size - prefix_len, CANON_AFTER)
                self.assertEqual(group.flush(['east']).result(10), {'east': 7})
                self.assertEqual(group.read_committed('east', 0).result(10),
                                 sector('CRASH-X0'))
                self.assertEqual(group.read_committed('east', 1).result(10),
                                 sector('CRASH-X1'))

            self._assert_legacy_and_repeated_reopen(
                base, east, prefix_len, prefix_bytes,
                sector('CRASH-X0'), sector('CRASH-X1'), epoch=7)

    def test_exit_at_after_commit_completes_shortening_on_reopen(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            east, prefix_len = seed_east_prefix(base)
            prefix_bytes = east.read_bytes()[:prefix_len]
            self._run_child(base, 'after_commit')
            # The decision and candidate are durable; the main image is not
            # shortened yet in the child.
            self.assertEqual(east.stat().st_size - prefix_len, REAL_FIVE_TAIL)
            self.assertTrue((base / 'state' / 'reclaim.journal').exists())
            self.assertTrue(any(p.name == 'reclaim-east.tail'
                                 for p, _ in tail_aux_files(base)))

            with self._open(base) as group:
                # Reopen completes the decided shortening deterministically.
                self.assertEqual(east.stat().st_size - prefix_len, CANON_AFTER)
                self.assertEqual(tail_aux_files(base), [])
                values = group.read_many(
                    [('east', 0), ('east', 1), ('cold', 0)]).result(10)
                self.assertEqual(values[0], sector('E404'))
                self.assertEqual(values[1], sector('E414'))
                self.assertEqual(values[2], sector('CCOLD0'))
                self.assertEqual(
                    group.flush(['east', 'west', 'cold']).result(10),
                    {'east': 6, 'west': 0, 'cold': 1})
                # The released quota admits a same-size barrier directly.
                group.write('east', 0, sector('CRASH-Y0'))
                group.write('east', 1, sector('CRASH-Y1'))
                self.assertEqual(group.flush(['east']).result(10), {'east': 7})
                self.assertEqual(group.read_committed('east', 0).result(10),
                                 sector('CRASH-Y0'))
                self.assertEqual(group.read_committed('east', 1).result(10),
                                 sector('CRASH-Y1'))

            self._assert_legacy_and_repeated_reopen(
                base, east, prefix_len, prefix_bytes,
                sector('CRASH-Y0'), sector('CRASH-Y1'), epoch=7)

    def _assert_legacy_and_repeated_reopen(self, base, east, prefix_len,
                                          prefix_bytes, s0, s1, epoch):
        # The old Device reads the latest bytes and actual epoch.
        with Device(east, sectors=SECTORS, sector_size=SS) as dev:
            self.assertEqual(dev.read_committed(0).result(10), s0)
            self.assertEqual(dev.read_committed(1).result(10), s1)
            self.assertEqual(dev.flush().result(10), epoch)
        # Repeated quota reopens converge on the same view and keep the
        # protected prefix identical.
        for _ in range(2):
            with self._open(base) as group:
                values = group.read_many([('east', 0), ('east', 1)]).result(10)
                self.assertEqual(values, (s0, s1))
                self.assertEqual(group.flush(['east']).result(10)['east'],
                                 epoch)
            self.assertEqual(east.read_bytes()[:prefix_len], prefix_bytes)
        self.assertEqual(tail_aux_files(base), [])
        self.assertLessEqual(state_bytes(base / 'state'), 64 * 1024)


if __name__ == '__main__':
    unittest.main()
