"""Test phần logic không cần model: python -m unittest test_cube -v"""

import argparse
import unittest

import cube

QUESTION = '''Write a Python program that extracts all email addresses from a given text.
Input:
A text: "Contact us at support@nlp.com or info@textprocessing.ai for more details."
Desired Output:
['support@nlp.com', 'info@textprocessing.ai']'''


class FakeBackend:
    """Trả lần lượt các câu trả lời soạn sẵn, ghi lại messages nhận được."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, temperature, max_tokens):
        self.calls.append(list(messages))
        return self.replies.pop(0)


def make_args(**kw):
    defaults = dict(temperature=0.1, max_tokens=256, no_run=False, verbose=False)
    defaults.update(kw)
    return argparse.Namespace(**defaults)


class TestHelpers(unittest.TestCase):
    def test_extract_code_from_fence(self):
        text = "Here:\n```python\nprint(1)\n```\nDone"
        self.assertEqual(cube.extract_python_code(text), "print(1)")

    def test_extract_code_picks_longest_block(self):
        text = "```\nx\n```\n```python\nimport re\nprint(2)\n```"
        self.assertEqual(cube.extract_python_code(text), "import re\nprint(2)")

    def test_extract_code_without_fence(self):
        self.assertEqual(cube.extract_python_code("  print(3)\n"), "print(3)")

    def test_parse_expected_output(self):
        self.assertEqual(
            cube.parse_expected_output(QUESTION),
            "['support@nlp.com', 'info@textprocessing.ai']",
        )
        self.assertIsNone(cube.parse_expected_output("Viết hàm đảo chuỗi"))

    def test_parse_expected_output_same_line(self):
        q = "Extract emails.\nDesired Output: ['a@b.com', 'c@d.org']"
        self.assertEqual(cube.parse_expected_output(q), "['a@b.com', 'c@d.org']")

    def test_outputs_match(self):
        self.assertTrue(cube.outputs_match("Hello  \n\n", "Hello"))
        self.assertTrue(cube.outputs_match('["a", "b"]', "['a', 'b']"))
        self.assertFalse(cube.outputs_match("Hello", "Hello!"))

    def test_run_code(self):
        self.assertEqual(cube.run_code("print('xin chào')").stdout.strip(), "xin chào")
        res = cube.run_code("raise ValueError('boom')")
        self.assertFalse(res.ok)
        self.assertIn("boom", res.stderr)

    def test_run_code_timeout(self):
        res = cube.run_code("while True: pass", timeout=1)
        self.assertFalse(res.ok)
        self.assertIn("Timeout", res.stderr)

    def test_check_code(self):
        self.assertIn("cú pháp", cube.check_code("print(", None, run=True))
        self.assertIsNone(cube.check_code("print([1, 2])", "[1, 2]", run=True))
        self.assertIn("output sai", cube.check_code("print(1)", "2", run=True))
        self.assertIsNone(cube.check_code("print(1)", "2", run=False))


class TestSolve(unittest.TestCase):
    GOOD = (
        "```python\nimport re\n"
        "text = \"Contact us at support@nlp.com or info@textprocessing.ai for more details.\"\n"
        "print(re.findall(r'[\\w.+-]+@[\\w-]+\\.[\\w.]+', text))\n```"
    )

    def test_first_answer_ok(self):
        backend = FakeBackend([self.GOOD])
        code = cube.solve(backend, QUESTION, make_args())
        self.assertIn("re.findall", code)
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(backend.calls[0][0]["role"], "system")

    def test_wrong_output_triggers_fix(self):
        backend = FakeBackend(["```python\nprint([])\n```", self.GOOD])
        code = cube.solve(backend, QUESTION, make_args())
        self.assertIn("re.findall", code)
        self.assertEqual(len(backend.calls), 2)
        feedback = backend.calls[1][-1]["content"]
        self.assertIn("output sai", feedback)
        self.assertIn("support@nlp.com", feedback)


if __name__ == "__main__":
    unittest.main()
