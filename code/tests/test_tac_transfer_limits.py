from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from mas_faults.tac.runtime import TACSession
from mas_faults.tac.contracts import TACError


class TransferLimitTests(unittest.TestCase):
    def test_export_stops_before_writing_more_than_allowed_bytes(self):
        actual=subprocess.Popen
        def source(command,**options):
            self.assertEqual(command[:2],["docker","cp"])
            return actual([sys.executable,"-c","import sys;sys.stdout.buffer.write(b'x'*128)"],**options)
        with tempfile.TemporaryDirectory() as directory:
            session=TACSession("sde-install-go",Path(directory))
            target=Path(directory)/"workspace.tar"
            with patch("mas_faults.tac.runtime.subprocess.Popen",side_effect=source):
                with self.assertRaises(TACError):
                    session._workspace_export(target,max_bytes=32)
            self.assertLessEqual(target.stat().st_size,32)


if __name__ == "__main__":
    unittest.main()
