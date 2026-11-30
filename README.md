# Block device flush barriers

`Device` exposes async sector `write`, `read_committed`, and `flush` through futures on one device worker. A successful write future confirms staging. A successful flush future returns the durable epoch for the preceding queue prefix after appending a complete checksummed frame and calling `fsync`. Reopening reconstructs the durable view. Recovery discards an incomplete terminal frame and reports a complete checksum mismatch. The demonstration cuts a real child process after frame data reaches the file and before its checksum is written.

One owner opens each image. The request queue is bounded. Writes since the last barrier are held in memory and the image grows with every nonempty flush. This models a controlled process interruption. A complete valid frame may be recovered if the process stops after writing it but before the caller observes the future. Examples use synthetic sectors in a temporary image.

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
