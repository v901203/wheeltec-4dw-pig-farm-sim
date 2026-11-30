"""Atomic progress publication and bounded reads of legacy non-atomic writers."""
import json
import os
from pathlib import Path
import tempfile
import time


def write_json_atomic(path,value):
    path=Path(path)
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as stream:
            json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush()
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def read_json_retry(path,attempts=6,delay=.05):
    if attempts<1:raise ValueError('attempts must be positive')
    for i in range(attempts):
        try:return json.loads(Path(path).read_text())
        except (json.JSONDecodeError,FileNotFoundError):
            if i==attempts-1:raise
            time.sleep(delay*(2**i))
