import unittest
from mas_faults.theagentcompany_communication_real import summarize_runs


class ExperimentErrorTests(unittest.TestCase):
    def test_grading_errors_are_excluded_from_task_success_denominators(self):
        good={"condition":"clean","official_task_success":True,"final_task_success":True,
              "propagation_class":"clean","observed_A_symptom":["none"],"observed_M_consequence":["none"]}
        error={"condition":"clean","official_task_success":None,"final_task_success":None,
               "propagation_class":"evaluation_error","observed_A_symptom":["none"],
               "observed_M_consequence":["none"],"evaluation_status":"error"}
        result=summarize_runs([good,error])
        self.assertEqual(result["runs"],1)
        self.assertEqual(result["invalid_runs"],1)
        self.assertEqual(result["scheduled_runs"],2)
        self.assertEqual(result["by_condition"]["clean"]["final_failure_count"],0)


if __name__ == "__main__":
    unittest.main()
