import tempfile
import unittest
import subprocess
from pathlib import Path
from unittest.mock import Mock, patch
from mas_faults.tac.runtime import TACSession, RuntimeConfig
from mas_faults.tac.contracts import TACError

class CleanupTests(unittest.TestCase):
    def test_forward_cleanup_accepts_a_rule_already_removed_by_docker(self):
        session=TACSession("sde-install-go",Path("/unused"))
        session.forward_rule=["example"]
        missing=subprocess.CompletedProcess([],1,b"",b"iptables: Bad rule (does a matching rule exist in that chain?).")
        with patch("subprocess.run",side_effect=[missing,missing]):
            session._remove_forward_rule()
        denied=subprocess.CompletedProcess([],1,b"",b"sudo: a password is required")
        with patch("subprocess.run",side_effect=[denied,denied]),self.assertRaises(TACError):
            session._remove_forward_rule()

    def test_failed_resource_removal_remains_tracked_for_close_retry(self):
        session=TACSession("sde-install-go",Path("/unused"))
        session.containers=["probe"]
        session.docker=Mock(return_value=subprocess.CompletedProcess([],1,b"",b"busy"))
        self.assertFalse(session._discard("probe"))
        self.assertEqual(session.containers,["probe"])
        session.docker.return_value=subprocess.CompletedProcess([],0,b"",b"")
        self.assertTrue(session._discard("probe"))
        self.assertEqual(session.containers,[])

    def test_failed_docker_cleanup_preserves_failure_and_closes_relays(self):
        with tempfile.TemporaryDirectory() as root:
            session=TACSession("sde-install-go",Path(root))
            session.containers=[session.gateway,session.agent]
            session.docker=Mock(side_effect=TACError("daemon unavailable"))
            session.host_relays=Mock()
            session.model_relay=Mock()
            session.close()
            session.host_relays.close.assert_called_once()
            session.model_relay.close.assert_called_once()
            self.assertTrue(session.audit["cleanup_errors"])
            self.assertTrue((Path(root)/"tac-isolation-audit.json").exists())

    def test_invalid_endpoint_configuration_rejected_before_side_effects(self):
        for base in ("file:///tmp/key","http://secret@example.com","http://localhost/#fragment"):
            with self.subTest(base=base),self.assertRaises(TACError):
                RuntimeConfig(model_base_url=base)
