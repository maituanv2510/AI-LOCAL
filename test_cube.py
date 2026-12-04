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
        self.temperatures = []

    def chat(self, messages, temperature, max_tokens):
        self.calls.append(list(messages))
        self.temperatures.append(temperature)
        return self.replies.pop(0)


def make_args(**kw):
    defaults = dict(
        temperature=0.1, max_tokens=256, samples=2, fixed=False, no_run=False, verbose=False
    )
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
        self.assertTrue(cube.outputs_match("This is a test", '"This is a test"'))
        self.assertTrue(cube.outputs_match("'abc'", '"abc"'))
        self.assertFalse(cube.outputs_match("this is a test", '"This is a test"'))

    def test_run_code(self):
        self.assertEqual(cube.run_code("print('xin chào')").stdout.strip(), "xin chào")
        res = cube.run_code("raise ValueError('boom')")
        self.assertFalse(res.ok)
        self.assertIn("boom", res.stderr)

    def test_parse_test_cases(self):
        q = (
            "Check IPv4. Read the string from user input.\n"
            'Input: "192.168.1.1"\nDesired output: True\n\n'
            "Input: 256.1.1.1\nDesired output:\nFalse\n"
        )
        self.assertEqual(
            cube.parse_test_cases(q), [("192.168.1.1", "True"), ("256.1.1.1", "False")]
        )

    def test_run_code_with_stdin(self):
        res = cube.run_code("print(input()[::-1])", stdin="abc\n")
        self.assertEqual(res.stdout.strip(), "cba")

    def test_check_code_with_cases(self):
        code = "print(input() == 'ok')"
        self.assertIsNone(cube.check_code(code, None, True, [("ok", "True"), ("no", "False")]))
        problem = cube.check_code(code, None, True, [("ok", "True"), ("no", "True")])
        self.assertIn("Gõ vào: no", problem)

    def test_parse_examples_multiline(self):
        q = (
            "Requirement: count words.\nInput: A sentence.\nDesired output: number of words\n\n"
            "Example input 1: hello world\nExample output 1: 2\n\n"
            "Example input 2:\n3\na b c\nExample output 2:\n3\n"
        )
        self.assertEqual(cube.parse_examples(q), [("hello world", "2"), ("3\na b c", "3")])
        self.assertEqual(cube.parse_test_cases(q), [("hello world", "2"), ("3\na b c", "3")])

    def test_parse_examples_header_block(self):
        q = (
            "Convert to sentence case.\nInput: A string\nDesired Output: A string\n\n"
            'Example:\nInput: "nATURAL LANGUAGE PROCESSING is FUN."\n'
            'Output: "Natural language processing is fun."\n\n'
            "Example 2:\nInput:\n  hello   world \nOutput:\nHello world\n"
        )
        self.assertEqual(
            cube.parse_test_cases(q),
            [
                ("nATURAL LANGUAGE PROCESSING is FUN.", '"Natural language processing is fun."'),
                ("hello   world", "Hello world"),
            ],
        )

    def test_description_input_is_not_a_case(self):
        q = (
            "Check IPv4.\nInput: A string containing text.\nDesired output:\nTrue or False.\n\n"
            "Example input: 192.168.1.1\nExample output: True\n"
        )
        cases = cube.parse_test_cases(q)
        self.assertTrue(cases)
        self.assertNotIn("A string containing text.", [c[0] for c in cases])
        q_desc = "Check IPv4.\nInput: A string containing text.\nDesired output:\nTrue or False."
        self.assertEqual(cube.parse_test_cases(q_desc), [])

    def test_hardcoded_code_rejected_in_input_mode(self):
        problem = cube.check_code("s = '1.1.1.1'\nprint(True)", None, False, need_input=True)
        self.assertIn("input()", problem)
        self.assertIsNone(cube.check_code("print(input())", None, False, need_input=True))

    def test_strip_comments(self):
        code = (
            "# đọc dữ liệu\n"
            "def f(s):\n"
            '    """Kiểm tra IPv4."""\n'
            "    parts = s.split('.')  # tách theo dấu chấm\n"
            "\n\n\n"
            "    return len(parts) == 4\n"
            "print(f(input()))  # in kết quả\n"
            "print('# không phải comment')\n"
        )
        self.assertEqual(
            cube.strip_comments(code),
            "def f(s):\n"
            "    parts = s.split('.')\n"
            "\n"
            "    return len(parts) == 4\n"
            "print(f(input()))\n"
            "print('# không phải comment')",
        )
        # Thân hàm chỉ có docstring: giữ lại để code vẫn hợp lệ.
        self.assertIn('"""x"""', cube.strip_comments('def g():\n    """x"""\n'))
        self.assertEqual(cube.strip_comments("print("), "print(")

    def test_drop_input_prompts(self):
        self.assertEqual(
            cube.clean_code('s = input("Enter a string: ")  # nhập\nn = int(input(\'n = \'))\nt = input()'),
            "s = input()\nn = int(input())\nt = input()",
        )
        self.assertEqual(cube.drop_input_prompts("x = myinput('a')"), "x = myinput('a')")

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
        code = cube.solve(backend, QUESTION, make_args(fixed=True))
        self.assertIn("re.findall", code)
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(backend.calls[0][0]["role"], "system")

    def test_wrong_output_triggers_fix(self):
        backend = FakeBackend(["```python\nprint([])\n```", self.GOOD])
        code = cube.solve(backend, QUESTION, make_args(fixed=True))
        self.assertIn("re.findall", code)
        self.assertEqual(len(backend.calls), 2)
        feedback = backend.calls[1][-1]["content"]
        self.assertIn("output sai", feedback)
        self.assertIn("support@nlp.com", feedback)

    def test_repeated_code_switches_to_fresh_samples(self):
        bad = "```python\nprint([])\n```"
        backend = FakeBackend([bad, bad, self.GOOD])
        code = cube.solve(backend, QUESTION, make_args(fixed=True))
        self.assertIn("re.findall", code)
        self.assertEqual(len(backend.calls), 3)
        # Lần 3 là sinh mới: không kèm lịch sử sửa, temperature cao.
        self.assertEqual(len(backend.calls[2]), 2)
        self.assertEqual(backend.temperatures[2], cube.SAMPLE_TEMPERATURE)

    def test_all_attempts_fail_returns_last_code(self):
        replies = [f"```python\nprint({i})\n```" for i in range(5)]
        backend = FakeBackend(replies)
        code = cube.solve(backend, QUESTION, make_args(fixed=True, samples=2))
        self.assertEqual(code, "print(4)")
        self.assertEqual(len(backend.calls), cube.MAX_FIX_ATTEMPTS + 1 + 2)

    def test_user_input_question_uses_stdin_mode(self):
        q = (
            "Check if a string is a palindrome. Read it from user input.\n"
            "Input: level\nDesired output: True\n\nInput: abc\nDesired output: False"
        )
        fixed = "```python\ninput()\nprint('level' == 'level'[::-1])\n```"  # đọc nhưng bỏ qua
        good = "```python\ns = input()\nprint(s == s[::-1])\n```"
        backend = FakeBackend([fixed, good])
        code = cube.solve(backend, q, make_args())
        self.assertIn("input()", code)
        self.assertIn(cube.INPUT_RULE_STDIN, backend.calls[0][0]["content"])
        self.assertIn("Gõ vào: abc", backend.calls[1][-1]["content"])

    def test_default_mode_feeds_examples_from_keyboard(self):
        q = (
            "Check whether a string is a valid IPv4 address.\n"
            "Input: A string containing text.\nDesired output:\nTrue or False.\n"
            "Example input: 192.168.1.1\nExample output: True\n"
            "Example input: 256.1.1.1\nExample output: False\n"
        )
        hardcoded = "```python\nip = '192.168.1.1'\nprint(True)\n```"
        good = (
            "```python\ndef ok(s):\n    p = s.split('.')\n"
            "    return len(p) == 4 and all(x.isdigit() and int(x) <= 255 for x in p)\n"
            "print(ok(input().strip()))\n```"
        )
        backend = FakeBackend([hardcoded, good])
        code = cube.solve(backend, q, make_args())
        self.assertIn("input()", code)
        self.assertIn("256.1.1.1", backend.calls[0][1]["content"])  # ví dụ được nhắc lại cho model
        self.assertIn("gán cứng", backend.calls[1][-1]["content"])

    def test_analysis_before_code_is_ignored(self):
        reply = "- Cần tìm email trong text\n- Giữ đúng thứ tự\n\n" + self.GOOD
        backend = FakeBackend([reply])
        self.assertIn("re.findall", cube.solve(backend, QUESTION, make_args(fixed=True)))


if __name__ == "__main__":
    unittest.main()
