"""Runnable walkthrough of the member tail quota and explicit reclaim.

Run with:  python3 -B tail_quota_demo.py

It seeds the protected BLK1 prefix with the standalone ``Device`` entry, opens
a quota-enabled ``DeviceGroup``, fills the quota with hot-sector rewrites,
shows a ``TailQuotaExceeded`` refusal that leaves staging intact, reclaims the
space explicitly, and retries the original barrier without restaging.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

from device import Device, DeviceGroup, TailQuotaExceeded


def sector(text, size=4096):
    return text.encode().ljust(size, b'_')[:size]


def main():
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        east = base / 'east.img'
        west = base / 'west.img'
        cold = base / 'cold.img'

        # The fixed protected prefix is written through the legacy entry.
        with Device(east, sectors=16, sector_size=4096) as dev:
            dev.write(0, sector('protected seed'))
            print('protected prefix epoch:', dev.flush().result(5))

        quota = 45056
        members = {'east': east, 'west': west, 'cold': cold}
        with DeviceGroup(members, state_dir=base / 'state',
                         sectors=16, sector_size=4096,
                         tail_quota=('east', quota)) as group:
            # Five barriers repeatedly rewrite the same two hot sectors;
            # every GRP1 frame is retained until an explicit reclaim.
            for i in range(5):
                group.write('east', 0, sector(f'hot-{i}-0'))
                group.write('east', 1, sector(f'hot-{i}-1'))
                group.flush(['east']).result(5)

            # Stage the next values for both disks.
            group.write('east', 0, sector('next-east-0'))
            group.write('east', 1, sector('next-east-1'))
            group.write('west', 0, sector('next-west-0'))

            try:
                group.flush(['east', 'west']).result(5)
            except TailQuotaExceeded as exc:
                print('barrier refused:', exc)
                print('staging and committed bytes are untouched; '
                      'east epoch stays 6')

            # A member not involved in the refused barrier keeps serving.
            group.write('cold', 0, sector('cold-still-works'))
            print('independent cold barrier:',
                  group.flush(['cold']).result(5))

            # Explicitly reclaim east's append history.  The result reports
            # the contract tail occupancy before and the compact target after.
            reclaimed = group.reclaim_member('east').result(10)
            print('reclaim result:', reclaimed)

            # Retry the very same staged cross-disk barrier; no restaging.
            epochs = group.flush(['east', 'west']).result(5)
            print('retried barrier epochs:', epochs)
            print('east sector 0:',
                  group.read_committed('east', 0).result(5)[:16])
            print('west sector 0:',
                  group.read_committed('west', 0).result(5)[:16])

        # A clean close leaves plain BLK1 images the old Device can read.
        with Device(east, sectors=16, sector_size=4096) as dev:
            print('legacy Device east epoch:', dev.flush().result(5),
                  'sector 0:', dev.read_committed(0).result(5)[:16])
        with Device(west, sectors=16, sector_size=4096) as dev:
            print('legacy Device west epoch:', dev.flush().result(5),
                  'sector 0:', dev.read_committed(0).result(5)[:16])

    print('Done. If a reclaim future fails with DeviceError after its '
          'after_commit boundary (for example the callback raises OSError or '
          'the process exits), reopen the group with the same tail_quota '
          'configuration: recovery finishes the decided shortening. A '
          'before_commit failure needs no reopen: the same group can retry.')


if __name__ == '__main__':
    main()
