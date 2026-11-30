"""Child for decided-then-undecided recovery: exit on the second prepare."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from device import DeviceGroup  # noqa: E402

BASE = Path(sys.argv[1])
members = {'a': BASE / 'a.img'}
seen = {'prepare': 0}


def checkpoint(stage, names):
    if stage == 'after_prepare':
        seen['prepare'] += 1
        if seen['prepare'] >= 2:
            os._exit(17)


with DeviceGroup(members, state_dir=BASE / 'state',
                 sectors=8, sector_size=4, on_checkpoint=checkpoint) as group:
    group.write('a', 0, b'TWO0').result(10)
    group.flush(['a']).result(10)       # epoch 2, fully decided
    group.write('a', 0, b'TRE0').result(10)
    group.flush(['a']).result(10)       # undecided epoch 3 prepare
