"""Offline tests for the parts that do not need the model."""
import unittest

import agent
import db
import extract
import retrieve


class Tests(unittest.TestCase):
    def setUp(self):
        import os
        os.environ["DB_PATH"] = ":memory:"
        self.con = db.connect()
        info = {"company": "A", "role": "B", "batches": [2027], "stipend": "", "deadline": "2099-01-01", "links": []}
        self.id = db.add_notice(self.con, "raw", info, ["raw"], [[1.0, 0.0]])

    def test_eligibility(self):
        self.assertTrue(agent.check_eligibility(self.con, self.id, 2027)["eligible"])
        self.assertFalse(agent.check_eligibility(self.con, self.id, 2026)["eligible"])

    def test_deadlines(self):
        self.assertEqual(len(agent.upcoming_deadlines(self.con, "2026-12-27")), 1)

    def test_fusion_and_split(self):
        self.assertEqual(retrieve.fuse([[1, 2], [2, 3]])[0], 2)
        self.assertGreater(len(extract.split("x" * 1500)), 1)


if __name__ == "__main__":
    unittest.main()
