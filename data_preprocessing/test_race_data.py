import csv
import json
import tempfile
import unittest
from pathlib import Path

from race_data import convert, format_question, read_questions
from dataset_stat import summarize


class DataTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "quiz.jsonl"
        self.out = self.path.parent / "out"
        self.record = dict(article=["a", "b"], question="c", answer_text="correct", distractor=["one", "two"])

    def write(self, *records):
        self.path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")

    def test_distinct_questions_and_deduplicated_targets(self):
        self.write(self.record, self.record, dict(self.record, distractor="three"),
                   dict(self.record, article="a", question="bc"))
        convert(self.path, self.out)
        with (self.out / "quiz_cqa_dall_a.csv").open(encoding="utf-8") as f:
            rows = list(csv.reader(f))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0], ["a b [SEP] c [SEP] correct", "one two [SEP] three", "correct"])

    def test_formats_share_a_directory(self):
        self.write(dict(article="At home", question="What?", options=["綠茶", "tea, milk", "soup"], answer="b"))
        for bart in (False, True):
            convert(self.path, self.out, bart)
        self.assertEqual(len(list(self.out.glob("*.csv"))), 8)
        for path in self.out.glob("*.csv"):
            summarize(path)
        with (self.out / "quiz_cqa_dall_a_bart.csv").open(encoding="utf-8") as f:
            self.assertEqual(next(csv.reader(f)), ["At home </s> What? </s> tea, milk", "綠茶 /// soup", "tea, milk"])

    def test_bad_record_shows_line_and_preserves_previous_files(self):
        self.write(self.record)
        convert(self.path, self.out)
        orig = {p: p.read_bytes() for p in self.out.iterdir()}
        for value in ("correct", "[SEP]", [], 4):
            self.write(self.record, dict(self.record, distractor=value))
            with self.assertRaisesRegex(ValueError, "quiz.jsonl:2"):
                convert(self.path, self.out)
            self.assertEqual(orig, {p: p.read_bytes() for p in self.out.iterdir()})

    def test_empty_input_and_wrong_key(self):
        self.write()
        with self.assertRaisesRegex(ValueError, "no questions"):
            read_questions(self.path, False)
        for key in ("", "AB", "C", 1):
            self.write(dict(article="a", question="q", options=["a", "b"], answer=key))
            with self.assertRaisesRegex(ValueError, "answer"):
                read_questions(self.path, True)

    def test_bart_can_use_second_half_of_budget(self):
        class Words:
            tokenize = str.split

        for bart, limit in ((False, 512), (True, 1024)):
            source, targets = format_question("word " * 2000, "why?", "yes", ["no"], bart, Words)
            self.assertEqual(len(source.split()) + 2, limit)
            self.assertTrue(source.endswith("yes"))
            self.assertEqual(targets, "no")
            with self.assertRaisesRegex(ValueError, "no room"):
                format_question("a", "why? " * 1100, "yes", ["no"], bart, Words)

    def test_mismatched_answer(self):
        self.path.write_text("a [SEP] q [SEP] a,b,c\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "inconsistent answer"):
            summarize(self.path)
