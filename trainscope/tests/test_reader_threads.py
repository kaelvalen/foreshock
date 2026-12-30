"""Reading a recording must leave no Arrow thread behind: one that still holds a Python
object while the interpreter shuts down keeps the process from ever exiting."""

import subprocess
import sys

import pytest

CODE = """
import io, os
import pyarrow as pa, pyarrow.ipc as ipc
from trainscope.io.writer import read_arrow_rows_bytes
table = pa.table({"a": [1, 2, 3]})
files = []
for new in (ipc.new_file, ipc.new_stream):
    out = io.BytesIO()
    with new(out, table.schema) as w:
        w.write_table(table)
    files.append(out.getvalue())
before = len(os.listdir("/proc/self/task"))
assert all(len(read_arrow_rows_bytes(f)) == 3 for f in files)
assert len(os.listdir("/proc/self/task")) == before
"""


@pytest.mark.skipif(sys.platform != "linux", reason="counts threads through /proc")
def test_reading_starts_no_background_thread():
    subprocess.run([sys.executable, "-c", CODE], check=True, timeout=60)
