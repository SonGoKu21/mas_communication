import importlib
import unittest


class ToolProtocolTests(unittest.TestCase):
    def test_only_registered_structured_tool_calls_are_decoded(self):
        try:
            module=importlib.import_module("mas_faults.tac.tool_protocol")
        except ImportError as error:
            self.fail(f"text-compatible tool protocol missing: {error}")
        name,args=module.parse_tool_response('{"name":"run_shell","arguments":{"command":"id"}}',{"run_shell"})
        self.assertEqual((name,args),("run_shell",{"command":"id"}))
        name,args=module.parse_tool_response('[{"name":"run_shell","arguments":"{\\"command\\":\\"id\\"}"}]',{"run_shell"})
        self.assertEqual((name,args),("run_shell",{"command":"id"}))
        for text in ('not-json','[]','{"name":[],"arguments":{}}','{"name":"host_exec","arguments":{}}','{"name":"run_shell","arguments":"id"}'):
            with self.subTest(text=text),self.assertRaises(RuntimeError):
                module.parse_tool_response(text,{"run_shell"})


if __name__ == "__main__":
    unittest.main()
