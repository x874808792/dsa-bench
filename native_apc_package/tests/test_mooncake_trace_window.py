import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from test_mooncake_trace import fixture

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('window', ROOT / 'scripts/run_mooncake_trace.py')
window = importlib.util.module_from_spec(spec)
spec.loader.exec_module(window)


def batch(rid, seq):
    es = [dict(e, request_id=rid, remote_request_id='p-' + rid)
          for e in fixture()]
    es.append(dict(schema=1, event='proxy_route', ns=100, stream_id='proxy',
                   run_id='r', request_id='client-' + rid,
                   remote_request_id='p-' + rid, remote_engine_id='p', seq=seq))
    for i, e in enumerate(es[:-1]):
        e['seq'] = seq + i
    return ''.join(json.dumps(e) + '\n' for e in es)


class WindowTests(unittest.TestCase):
    def test_two_rounds_same_run_id_no_restart(self):
        with tempfile.TemporaryDirectory() as d:
            live = Path(d, 'live'); live.mkdir()
            log = live / 'mooncake-live.jsonl'
            log.write_text(batch('old', 1))
            for index in (1, 2):
                data = batch('new' + str(index), index * 100)
                # Old stream has arbitrary sequence offset; window continuity
                # is checked internally, without fabricating stream_end events.
                cmd = [sys.executable, '-c',
                       'import pathlib,sys; p=pathlib.Path(sys.argv[1]); '
                       'f=p.open("a"); f.write(sys.argv[2]); f.close()', str(log), data]
                out = Path(d, 'out' + str(index))
                with patch('builtins.print'):
                    rc = window.main(['--trace-dir', str(live), '--out', str(out),
                                      '--expected-requests', '1', '--'] + cmd)
                self.assertEqual(rc, 0)
                summary = json.loads((out / 'summary.json').read_text())
                self.assertEqual(summary['counts'], {'OK': 1})
                self.assertEqual(summary['run_ids'], ['r'])
                self.assertIn('new' + str(index), (out / 'requests.csv').read_text())
                self.assertNotIn('old', (out / 'requests.csv').read_text())

    def test_deleted_file_can_be_captured_via_fd(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, 'mooncake-x.jsonl')
            with p.open('w+b') as writer:
                writer.write(b'old\n'); writer.flush(); p.unlink()
                capture = window.Capture([], [f'/proc/{os.getpid()}/fd/{writer.fileno()}'])
                try:
                    capture.discover(True)
                    writer.write(batch('new', 20).encode()); writer.flush()
                    events, _ = capture.finish(Path(d))
                    self.assertFalse(capture.warnings)
                    rows, _, _ = window.summarize(events)
                    self.assertEqual(rows[0]['status'], 'OK')
                finally:
                    capture.close()

    def test_new_stream_and_incomplete_records(self):
        with tempfile.TemporaryDirectory() as d:
            live = Path(d, 'live'); live.mkdir()
            capture = window.Capture([live], [])
            try:
                capture.discover(True)
                (live / 'mooncake-new.jsonl').write_text(batch('new', 1) + '{')
                events, _ = capture.finish(Path(d))
                self.assertTrue(capture.warnings)
                self.assertTrue(events)
            finally:
                capture.close()

    def test_sequence_gap_detected(self):
        with tempfile.TemporaryDirectory() as d:
            capture = window.Capture([d], [])
            try:
                capture.discover(True)
                lines = batch('new', 1).splitlines()
                del lines[3]
                Path(d, 'mooncake-x.jsonl').write_text('\n'.join(lines) + '\n')
                capture.finish(Path(d))
                self.assertTrue(any('Missing sequence' in w for w in capture.warnings))
            finally:
                capture.close()

    def test_truncation_detected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, 'mooncake-x.jsonl'); p.write_text(batch('old', 1))
            capture = window.Capture([d], [])
            try:
                capture.discover(True)
                p.write_text('')
                capture.finish(Path(d))
                self.assertTrue(any('truncated' in w for w in capture.warnings))
            finally:
                capture.close()

    def test_no_events_and_command_failure(self):
        with tempfile.TemporaryDirectory() as d:
            live = Path(d, 'live'); live.mkdir()
            for exit_code in (0, 7):
                with patch('builtins.print'):
                    rc = window.main(['--trace-dir', str(live), '--out', d + '/out' + str(exit_code),
                                      '--expected-requests', '1', '--', sys.executable,
                                      '-c', f'raise SystemExit({exit_code})'])
                self.assertEqual(rc, exit_code or 2)

    def test_wrong_expected_count_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            live = Path(d, 'live'); live.mkdir()
            def emit(_):
                (live / 'mooncake-new.jsonl').write_text(batch('new', 1))
                return 0
            with patch.object(window.subprocess, 'call', side_effect=emit), patch('builtins.print'):
                rc = window.main(['--trace-dir', str(live), '--out', d + '/out',
                                  '--expected-requests', '2', '--', 'benchmark'])
            self.assertEqual(rc, 2)


if __name__ == '__main__':
    unittest.main()
