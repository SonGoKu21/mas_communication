import importlib
import io
import json
import tarfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch


class IsolationContracts(unittest.TestCase):
    def setUp(self):
        try:
            self.c = importlib.import_module("mas_faults.tac.contracts")
        except ImportError as error:
            self.fail(f"isolated TAC contracts are missing: {error}")

    def archive(self, name, *, link=None, kind=None, data=b"ok"):
        output = io.BytesIO()
        with tarfile.open(fileobj=output, mode="w") as archive:
            item = tarfile.TarInfo(name)
            if link is not None:
                item.type = tarfile.SYMTYPE
                item.linkname = link
            elif kind:
                item.type = kind
            else:
                item.size = len(data)
            archive.addfile(item, io.BytesIO(data) if item.isfile() else None)
        return output.getvalue()

    def test_only_reviewed_task_profiles_are_accepted(self):
        profile = self.c.load_profile("sde-install-go")
        self.assertEqual(profile.probes, (("go", "version"),))
        self.assertEqual(len(profile.grader_sha256), 64)
        self.assertEqual(self.c.load_profile("sde-install-openjdk").probes, (("java", "--version"),))
        for task in ("../sde-install-go", "missing-task", "sde-install-go;true"):
            with self.subTest(task=task), self.assertRaises(self.c.TACError):
                self.c.load_profile(task)

    def test_artifacts_reject_traversal_escaping_links_devices_and_oversize(self):
        bad = [self.archive("../utils/eval.py"), self.archive("/utils/eval.py"),
               self.archive("a", link="../../utils"), self.archive("a", link="/utils"),
               self.archive("pipe", kind=tarfile.FIFOTYPE), self.archive("dev", kind=tarfile.CHRTYPE)]
        for data in bad:
            with self.subTest(data=data[:80]), self.assertRaises(self.c.TACError):
                self.c.validate_workspace_archive(io.BytesIO(data))
        with self.assertRaises(self.c.TACError):
            self.c.validate_workspace_archive(io.BytesIO(self.archive("file", data=b"12345")), max_bytes=4)

    def test_artifacts_allow_normal_workspace_paths_and_internal_links(self):
        self.assertEqual(self.c.validate_workspace_archive(io.BytesIO(self.archive("./repo/LICENSE.txt"))), 1)
        self.assertEqual(self.c.validate_workspace_archive(io.BytesIO(self.archive("repo/link", link="LICENSE.txt"))), 1)

    def test_archive_never_extracts_through_an_agent_symlink_parent(self):
        output = io.BytesIO()
        with tarfile.open(fileobj=output,mode="w") as archive:
            for name,target in (("a","."),("a/b/c","../../utils")):
                item=tarfile.TarInfo(name);item.type=tarfile.SYMTYPE;item.linkname=target
                archive.addfile(item)
            item=tarfile.TarInfo("a/b/c/eval.py");item.size=3
            archive.addfile(item,io.BytesIO(b"bad"))
        with self.assertRaises(self.c.TACError):
            self.c.validate_workspace_archive(io.BytesIO(output.getvalue()))

    def test_link_targets_cannot_escape_after_kernel_symlink_resolution(self):
        output=io.BytesIO()
        with tarfile.open(fileobj=output,mode="w") as archive:
            for name,target in (("a","."),("respondent_counts.xlsx","a/../utils/respondent_counts.xlsx")):
                item=tarfile.TarInfo(name);item.type=tarfile.SYMTYPE;item.linkname=target
                archive.addfile(item)
        with self.assertRaises(self.c.TACError):
            self.c.validate_workspace_archive(io.BytesIO(output.getvalue()))

    def test_public_proxy_policy_rejects_private_metadata_and_unapproved_hosts(self):
        allowed = ("go.dev", "dl.google.com")
        self.assertEqual(self.c.proxy_target("go.dev", 443, allowed, ["142.250.1.2"]), "142.250.1.2")
        for host, port, addresses in [("go.dev",443,["127.0.0.1"]), ("go.dev",443,["169.254.169.254"]),
                                      ("go.dev",443,["10.0.0.1"]), ("go.dev",443,["::1"]),
                                      ("go.dev",443,["142.250.1.2","192.168.1.1"]),
                                      ("go.dev.evil.test",443,["142.250.1.2"]),
                                      ("go.dev",8004,["142.250.1.2"])]:
            with self.subTest(host=host,port=port,addresses=addresses), self.assertRaises(self.c.TACError):
                self.c.proxy_target(host,port,allowed,addresses)

    def test_grade_channel_binds_nonce_task_run_image_and_process_exit(self):
        expected = {"run_id":"run-a", "task":"sde-install-go", "image_id":"sha256:abc", "nonce":"private"}
        grade = {"checkpoints":[{"total":1,"result":True},{"total":1,"result":True}],"final_score":{"total":2,"result":2}}
        envelope = {**expected,"kind":"result","evaluation":grade}
        self.assertEqual(self.c.accept_grade(envelope, expected, 0), grade)
        for key in expected:
            with self.subTest(key=key), self.assertRaises(self.c.TACError):
                self.c.accept_grade({**envelope,key:"wrong"},expected,0)
        for exit_code in (1,124,None,False):
            with self.subTest(exit_code=exit_code), self.assertRaises(self.c.TACError):
                self.c.accept_grade(envelope,expected,exit_code)

    def test_grade_schema_rejects_forged_totals_and_nonfinite_values(self):
        identity = {"run_id":"r","task":"sde-install-go","image_id":"i","nonce":"n"}
        for grade in ({}, {"checkpoints":[],"final_score":{"result":2,"total":2}},
                      {"checkpoints":[{"result":1,"total":1}],"final_score":{"result":2,"total":2}},
                      {"checkpoints":[{"result":1,"total":1}],"final_score":{"result":float("inf"),"total":1}},
                      {"checkpoints":[{"result":1,"total":1}],"final_score":{"result":True,"total":1}}):
            with self.subTest(grade=grade), self.assertRaises(self.c.TACError):
                self.c.accept_grade({**identity,"kind":"result","evaluation":grade},identity,0)

    def test_policy_is_default_deny_for_both_ip_families_and_validates_ports(self):
        from mas_faults.tac.netpolicy import policy_commands
        commands = policy_commands("172.30.0.2", [3128,8929])
        self.assertIn(["iptables","-P","OUTPUT","DROP"], commands)
        self.assertIn(["ip6tables","-P","OUTPUT","DROP"], commands)
        allows = [c for c in commands if "--dport" in c]
        self.assertEqual({c[c.index("--dport")+1] for c in allows}, {"3128","8929"})
        for address,ports in [("127.0.0.1",[3128]),("172.30.0.2",[0]),("172.30.0.2",[True]),("172.30.0.2",["3128;true"])]:
            with self.subTest(address=address,ports=ports), self.assertRaises(self.c.TACError):
                policy_commands(address,ports)

    def test_proxy_rejects_unknown_hosts_before_any_dns_request(self):
        from mas_faults.tac.gateway import DownloadProxy
        proxy = SimpleNamespace(server=SimpleNamespace(allowed_domains=("go.dev",)))
        with patch("socket.getaddrinfo",side_effect=AssertionError("unexpected DNS egress")):
            with self.assertRaises(self.c.TACError):
                DownloadProxy.target(proxy,"unapproved.example",443)

    def test_docker_commit_warnings_cannot_become_image_references(self):
        output=b"Flag --pause has been deprecated\nsha256:"+b"a"*64+b"\n"
        self.assertEqual(self.c.commit_image_id(output),"sha256:"+"a"*64)
        for data in (b"warning only",output+output):
            with self.subTest(data=data),self.assertRaises(self.c.TACError):
                self.c.commit_image_id(data)

    def test_host_forward_rule_is_scoped_only_to_this_private_bridge(self):
        from mas_faults.tac.netpolicy import host_forward_rule
        rule=host_forward_rule("br-abcdef012345","172.19.0.0/16","mas-tac-abcdef012345")
        self.assertEqual(rule[:8],["-i","br-abcdef012345","-o","br-abcdef012345","-s","172.19.0.0/16","-d","172.19.0.0/16"])
        for bridge,subnet in (("docker0","172.19.0.0/16"),("br-abcdef012345","0.0.0.0/0"),("br-abcdef012345","8.8.0.0/16")):
            with self.subTest(bridge=bridge,subnet=subnet),self.assertRaises(self.c.TACError):
                host_forward_rule(bridge,subnet,"mas-tac-abcdef012345")


if __name__ == "__main__":
    unittest.main()
