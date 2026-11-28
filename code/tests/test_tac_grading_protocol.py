import importlib
import json
import unittest


class GradingProtocolTests(unittest.TestCase):
    def setUp(self):
        try:
            self.p = importlib.import_module("mas_faults.tac.protocol")
        except ImportError as error:
            self.fail(f"trusted grading protocol is missing: {error}")
        self.identity = {"nonce":"secret", "run_id":"r", "task":"sde-install-go", "image_id":"sha256:x"}

    def test_only_bound_structured_frames_are_accepted(self):
        frame = {**self.identity,"kind":"probe","request_id":1,"operation":"run","command":["go","version"]}
        self.assertEqual(self.p.decode_frame(json.dumps(frame).encode(), self.identity), frame)
        for data in (b'not-json', b'[]', json.dumps({**frame,"nonce":"wrong"}).encode(), b'x'*1_048_577):
            with self.subTest(data=data[:40]), self.assertRaises(RuntimeError):
                self.p.decode_frame(data,self.identity)

    def test_command_delegation_is_narrow_and_never_a_host_shell(self):
        allowed = (("go","version"),)
        self.assertEqual(self.p.probe_command({"operation":"run","command":["go","version"]},allowed), ["go","version"])
        self.assertEqual(self.p.probe_command({"operation":"which","executable":"go"},allowed)[-1], "go")
        for request in ({"operation":"run","command":["sh","-c","echo 2"]},
                        {"operation":"run","command":["go","version","extra"]},
                        {"operation":"which","executable":"java"},
                        {"operation":"shell","command":"go version"}):
            with self.subTest(request=request), self.assertRaises(RuntimeError):
                self.p.probe_command(request,allowed)


if __name__ == "__main__":
    unittest.main()
