import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from progress_io import read_json_retry,write_json_atomic


class ProgressIOTests(unittest.TestCase):
    def test_atomic_replace_keeps_previous_file_until_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'progress.json';path.write_text('{"status":"old"}')
            import os
            replace=os.replace
            def checked(source,target):
                self.assertEqual(json.loads(path.read_text())['status'],'old')
                self.assertEqual(json.loads(Path(source).read_text())['status'],'new')
                replace(source,target)
            with patch('progress_io.os.replace',side_effect=checked):write_json_atomic(path,dict(status='new'))
            self.assertEqual(read_json_retry(path)['status'],'new')
            self.assertEqual(len(list(Path(tmp).iterdir())),1)

    def test_retry_transient_empty_or_partial_progress(self):
        with patch.object(Path,'read_text',side_effect=['','{"status":','{"status":"complete"}']),patch('progress_io.time.sleep') as sleep:
            self.assertEqual(read_json_retry('progress.json'),{'status':'complete'})
            self.assertEqual(sleep.call_count,2)

    def test_persistent_corruption_not_hidden(self):
        with patch.object(Path,'read_text',return_value=''),patch('progress_io.time.sleep'):
            with self.assertRaises(json.JSONDecodeError):read_json_retry('progress.json',attempts=2)


if __name__=='__main__':unittest.main()
