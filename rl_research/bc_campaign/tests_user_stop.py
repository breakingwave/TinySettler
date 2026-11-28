"""Fail closed when a user stops collection during a campaign."""
import tempfile
import unittest
from pathlib import Path
from .campaign import current_data_stop


class UserStopTests(unittest.TestCase):
    def test_stop_request_blocks_old_scope_until_data_frozen(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)
            self.assertIsNone(current_data_stop(p,2))
            (p/'round-2-user-stop-collection.json').write_text('{}')
            with self.assertRaisesRegex(RuntimeError,'No collection is permitted'):
                current_data_stop(p,2)
            marker=p/'round-2-current-data-stop.json';marker.write_text('{}')
            self.assertEqual(current_data_stop(p,2),marker)
            self.assertIsNone(current_data_stop(p,1))

    def test_marker_without_explicit_request_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)
            (p/'round-2-current-data-stop.json').write_text('{}')
            with self.assertRaisesRegex(RuntimeError,'explicit user stop request'):
                current_data_stop(p,2)
