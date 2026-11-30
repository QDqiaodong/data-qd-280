"""Child: many barriers forcing in-run GRP1 compaction, then hard exit.

Runs enough barriers that the on-disk GRP1 tail is compacted into a
full-state snapshot with a jumping epoch, then exits after a later decision
so the decision log is ahead of the last sealed trailer.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from device import DeviceGroup  # noqa: E402

BASE = Path(sys.argv[1])
members = {'a': BASE / 'a.img'}
decisions = {'n': 0}


def checkpoint(stage, names):
    if stage == 'after_decision':
        decisions['n'] += 1
        if decisions['n'] >= 7:
            os._exit(17)


with DeviceGroup(members, state_dir=BASE / 'state',
                 sectors=64, sector_size=4, on_checkpoint=checkpoint) as group:
    for i in range(7):
        group.write('a', i % 32, b'%04d' % i).result(10)
        group.flush(['a']).result(10)
