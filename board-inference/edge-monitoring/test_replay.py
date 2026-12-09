import unittest

from replay import Transition, replay, transitions


class EventTests(unittest.TestCase):
    def test_single_hit_is_ignored(self):
        self.assertEqual(list(transitions([True, False, True])), [])

    def test_brief_gap_does_not_split_visit(self):
        samples = [True, True, False, True] + [False] * 5
        self.assertEqual(list(transitions(samples)), [Transition(2, "enter"), Transition(9, "leave")])

    def test_reentry(self):
        samples = [True] * 3 + [False] * 5 + [True] * 2
        self.assertEqual([t.frame for t in transitions(samples)], [2, 8, 10])

    def test_duplicate_delivery(self):
        events = [Transition(2, "enter"), Transition(9, "leave")]
        self.assertEqual(replay(events + events), 2)

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            list(transitions([], leave_after=0))


if __name__ == "__main__":
    unittest.main()
