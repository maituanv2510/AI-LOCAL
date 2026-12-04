"""Cube-Python v3: trợ lý viết code Python chạy LLM local (GGUF).

Điểm mới so với app.py / appv2.py:
- Dùng đúng chat template của model (Qwen/ChatML, Llama...) thay vì ép [INST].
- Hai backend: chạy model trong tiến trình (llama-cpp-python) hoặc gọi API
  tương thích OpenAI (llama-server, LM Studio, Ollama...).
- Code sinh ra đọc dữ liệu từ bàn phím bằng input() (mặc định). Phần
  Input / Desired Output của đề chỉ là mô tả định dạng; các cặp
  "Example input:" / "Example output:" là ví dụ cụ thể dùng để kiểm tra.
  Cờ --fixed quay về kiểu cũ: gán cứng Input mẫu vào code.
- Tự kiểm tra: chạy thử code sinh ra, gõ từng Example input vào và so với
  Example output, sai thì gửi lỗi lại cho model sửa; sửa không được thì sinh
  thêm lời giải mới (temperature cao) và lấy bản đầu tiên chạy đúng.
- Model phân tích đề ngắn trước khi viết code.
- CLI + chế độ hỏi liên tục (REPL).

Ví dụ:
    python cube.py "Đếm số từ trong một câu"
    python cube.py -f de_bai.txt
    python cube.py                      # đọc đề từ de_mau.txt
    python cube.py -i                   # REPL, nhập đề, kết thúc bằng dòng trống
    python cube.py --backend server --url http://127.0.0.1:8080/v1
"""

from __future__ import annotations

import argparse
import ast
import glob
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import tokenize
import urllib.request
from dataclasses import dataclass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(BASE_DIR, ".venv", "Scripts" if sys.platform == "win32" else "bin",
                           "python.exe" if sys.platform == "win32" else "python")
BUNDLED_LIB_DIR = os.path.join(BASE_DIR, "runtime", "llama-b12387")
DEFAULT_QUESTION_FILE = os.path.join(BASE_DIR, "de_mau.txt")

# Model ưu tiên theo thứ tự, lấy file đầu tiên có trong thư mục repo.
PREFERRED_MODELS = [
    "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
    "Cube-Python_v2.gguf",
]
DEFAULT_CTX = 8192
DEFAULT_GPU_LAYERS = -1  # -1 = đẩy toàn bộ lên GPU, 0 = chỉ CPU
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_TOKENS = 1024
MAX_FIX_ATTEMPTS = 2
DEFAULT_SAMPLES = 4  # số lời giải sinh mới khi tự sửa không được
SAMPLE_TEMPERATURE = 0.8  # cao để các lời giải sinh mới khác nhau
RUN_TIMEOUT = 10  # giây cho mỗi lần chạy thử code

SYSTEM_PROMPT_TEMPLATE = """Bạn là trợ lý lập trình Python cho môn Xử lý ngôn ngữ tự nhiên (NLP).
Quy tắc:
- Trước khi viết code, phân tích ngắn (tối đa 5 gạch đầu dòng): đề yêu cầu chính xác điều gì,
  những chỗ dễ làm sai khi đối chiếu Input mẫu với Desired Output (phần tử lặp nhiều lần liên tiếp,
  chữ hoa/thường cần giữ nguyên, dấu câu, khoảng trắng...), và cách giải xử lý được các chỗ đó.
- Sau phần phân tích, trả lời bằng MỘT khối ```python hoàn chỉnh, chạy được ngay,
  KHÔNG có comment (#) và KHÔNG có docstring.
{input_rule}
- In kết quả bằng print() đúng định dạng của "Desired Output" (nếu có).
- Ưu tiên thư viện chuẩn (re, string, collections); chỉ dùng nltk/spaCy khi đề yêu cầu.
- Máy đã có sẵn: nltk (đủ dữ liệu, KHÔNG gọi nltk.download), spacy với model en_core_web_sm,
  scikit-learn, numpy, pandas."""
INPUT_RULE_FIXED = (
    "- Nếu đề có phần Input mẫu, gán trực tiếp dữ liệu mẫu vào biến trong code (KHÔNG dùng input())."
)
INPUT_RULE_STDIN = (
    "- Chương trình PHẢI đọc dữ liệu từ bàn phím bằng input() (mỗi dòng gõ vào là một lần input()).\n"
    "  KHÔNG gán cứng dữ liệu mẫu, KHÔNG truyền chuỗi gợi ý vào input(), KHÔNG in thêm chữ nào\n"
    "  ngoài kết quả.\n"
    "- Phần Input / Desired Output trong đề có thể chỉ mô tả định dạng (vd \"A string containing text\").\n"
    "  Các cặp Example input / Example output là ví dụ cụ thể: gõ Example input vào thì chương trình\n"
    "  phải in ra đúng Example output.\n"
    "- Nếu đề yêu cầu viết hàm (hoặc \"demonstrate using the sample input\"), vẫn viết hàm đó,\n"
    "  rồi ở cuối đọc dữ liệu bằng input(), gọi hàm và print() kết quả."
)
SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.format(input_rule=INPUT_RULE_FIXED)
SYSTEM_PROMPT_STDIN = SYSTEM_PROMPT_TEMPLATE.format(input_rule=INPUT_RULE_STDIN)

FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n?([\s\S]*?)```", re.IGNORECASE)
EXPECTED_RE = re.compile(
    r"(?:desired|expected)\s+output\s*:?[ \t]*\n?([\s\S]+)$", re.IGNORECASE
)
# Nhãn ví dụ cụ thể: "Example input:", "Example 2 output:", "Sample Input 1:", "Ví dụ input:"...
# Nội dung nằm sau dấu ':' cùng dòng và/hoặc các dòng bên dưới, tới nhãn kế tiếp.
EXAMPLE_LABEL_RE = re.compile(
    r"^[ \t]*(?:example|sample|test|ví dụ)\b[^\n:]{0,20}?\b(input|output)\b[ \t]*\d*[ \t]*:[ \t]*",
    re.IGNORECASE | re.MULTILINE,
)
# Dòng tiêu đề khối ví dụ: "Example:", "Example 2:", "Examples", "Sample:", "Ví dụ 1:"...
# Bên dưới là các dòng "Input:" / "Output:" thường.
EXAMPLE_HEADER_RE = re.compile(
    r"^[ \t]*(?:examples?|samples?|ví dụ|test ?cases?)[ \t]*\d*[ \t]*[:.]?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
PLAIN_LABEL_RE = re.compile(
    r"^[ \t]*(?:(?:desired|expected)[ \t]+)?(input|output)\b[ \t]*\d*[ \t]*:[ \t]*",
    re.IGNORECASE | re.MULTILINE,
)
# Kiểu đề cũ: "Input: ..." rồi "Desired output: ..." (mỗi phần một dòng).
CASE_RE = re.compile(
    r"^[ \t]*input\s*:[ \t]*(.+?)[ \t]*\n\s*(?:desired|expected)\s+output\s*:[ \t]*\n?[ \t]*(.+?)[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
# Code có đọc từ bàn phím không.
READS_INPUT_RE = re.compile(r"\binput\s*\(|sys\.stdin")


# =====================
# Xử lý đề bài và code
# =====================
def extract_python_code(text: str) -> str:
    """Lấy khối code dài nhất trong markdown; không có fence thì trả nguyên văn."""
    blocks = FENCE_RE.findall(text or "")
    if blocks:
        return max(blocks, key=len).strip()
    return (text or "").strip()


def strip_comments(code: str) -> str:
    """Bỏ comment '#' và docstring khỏi code, gộp các dòng trống liên tiếp.

    Không phân tích được (code lỗi cú pháp) thì trả nguyên văn để bước kiểm tra báo lỗi.
    """
    try:
        tree = ast.parse(code)
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (SyntaxError, tokenize.TokenError, IndentationError, ValueError):
        return code
    lines = code.splitlines()
    drop: set[int] = set()  # chỉ số dòng (từ 0) cần bỏ hẳn

    for tok in tokens:
        if tok.type == tokenize.COMMENT:
            row, col = tok.start
            before = lines[row - 1][:col].rstrip()
            if before:
                lines[row - 1] = before
            else:
                drop.add(row - 1)

    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = node.body
        first = body[0] if body else None
        is_doc = (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        )
        # Chỉ bỏ khi docstring đứng riêng các dòng và thân còn lệnh khác (không thì phải thêm pass).
        if is_doc and len(body) > 1 and body[1].lineno > first.end_lineno:
            drop.update(range(first.lineno - 1, first.end_lineno))

    out: list[str] = []
    for i, line in enumerate(lines):
        if i in drop:
            continue
        line = line.rstrip()
        if not line.strip() and (not out or not out[-1].strip()):
            continue  # gộp dòng trống liên tiếp, bỏ dòng trống đầu
        out.append(line)
    result = "\n".join(out).strip()
    try:
        ast.parse(result)
    except SyntaxError:
        return code
    return result


INPUT_PROMPT_RE = re.compile(
    r"""\binput\(\s*[rRuU]?(?:"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')\s*\)"""
)


def drop_input_prompts(code: str) -> str:
    """input("Enter a string: ") → input(): chuỗi gợi ý bị in lẫn vào kết quả."""
    result = INPUT_PROMPT_RE.sub("input()", code)
    try:
        ast.parse(result)
    except SyntaxError:
        return code
    return result


def clean_code(code: str) -> str:
    """Code sạch để dán vào test.py: không comment, không chuỗi gợi ý trong input()."""
    return drop_input_prompts(strip_comments(code))


def parse_expected_output(question: str) -> str | None:
    """Tách phần 'Desired Output:' / 'Expected Output:' ở cuối đề (nếu có)."""
    m = EXPECTED_RE.search(question)
    if not m:
        return None
    expected = m.group(1).strip()
    return expected or None


def _unquote(text: str) -> str:
    """'"192.168.1.1"' → '192.168.1.1'; không phải chuỗi literal thì giữ nguyên."""
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return text
    return value if isinstance(value, str) else text


def _clean_block(text: str) -> str:
    """Bỏ dòng trống đầu/cuối và khoảng trắng cuối dòng; giữ nguyên các dòng ở giữa."""
    lines = [ln.rstrip() for ln in text.splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(ln.strip() for ln in lines)


def parse_examples(question: str) -> list[tuple[str, str]]:
    """Các cặp (Example input, Example output) người dùng ghi thêm vào đề.

    Nhận hai kiểu ghi:
      Example input: ...          Example:
      Example output: ...         Input: ...
                                  Output: ...
    Mỗi phần có thể nhiều dòng; mỗi dòng input là một lần gõ vào input().
    """
    # (vị trí bắt đầu, vị trí sau nhãn, loại) — loại None là dòng tiêu đề "Example:".
    marks: list[tuple[int, int, str | None]] = [
        (m.start(), m.end(), m.group(1).lower()) for m in EXAMPLE_LABEL_RE.finditer(question)
    ]
    headers = list(EXAMPLE_HEADER_RE.finditer(question))
    for i, h in enumerate(headers):
        marks.append((h.start(), h.end(), None))
        stop = headers[i + 1].start() if i + 1 < len(headers) else len(question)
        for m in PLAIN_LABEL_RE.finditer(question, h.end(), stop):
            marks.append((m.start(), m.end(), m.group(1).lower()))
    marks.sort()

    pairs: list[tuple[str, str]] = []
    pending: str | None = None
    for i, (_, body_start, kind) in enumerate(marks):
        if kind is None:
            pending = None
            continue
        end = marks[i + 1][0] if i + 1 < len(marks) else len(question)
        body = _clean_block(question[body_start:end])
        if kind == "input":
            pending = "\n".join(_unquote(ln) for ln in body.splitlines())
        elif pending is not None:
            pairs.append((pending, body))
            pending = None
    return pairs


def _looks_concrete(value: str) -> bool:
    """'"192.168.1.1"', '42', 'level' là dữ liệu thật; 'A string containing text.' là mô tả."""
    try:
        ast.literal_eval(value)
        return True
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return not re.search(r"\s", value)


def parse_test_cases(question: str) -> list[tuple[str, str]]:
    """Các cặp (dữ liệu gõ vào, output mong muốn) để kiểm tra chương trình đọc input().

    Ưu tiên Example input/output. Không có thì dùng cặp Input / Desired output kiểu cũ,
    nhưng chỉ khi Input là dữ liệu cụ thể chứ không phải câu mô tả định dạng.
    """
    examples = parse_examples(question)
    if examples:
        return examples
    return [(_unquote(inp), out) for inp, out in CASE_RE.findall(question) if _looks_concrete(inp)]


def describe_cases(cases: list[tuple[str, str]]) -> str:
    """Nhắc lại cho model các ví dụ sẽ dùng để kiểm tra."""
    parts = ["Chương trình sẽ được kiểm tra bằng cách gõ từ bàn phím:"]
    for n, (typed, want) in enumerate(cases, 1):
        parts.append(f"Ví dụ {n} - gõ vào:\n{typed}\n→ phải in ra:\n{want}")
    return "\n\n".join(parts)


def syntax_error(code: str) -> str | None:
    try:
        ast.parse(code)
        return None
    except SyntaxError as e:
        line = (e.text or "").strip()
        return f"{e.msg} (line {e.lineno}, col {e.offset}). Dòng lỗi: {line}"


def _normalize(text: str) -> str:
    lines = [ln.rstrip() for ln in text.strip().splitlines()]
    return "\n".join(ln for ln in lines if ln)


def outputs_match(actual: str, expected: str) -> bool:
    """So khớp linh hoạt: bỏ khoảng trắng thừa, chấp nhận khác nháy ' và " của literal."""
    a, e = _normalize(actual), _normalize(expected)
    if a == e:
        return True
    errors = (ValueError, SyntaxError, TypeError, MemoryError, RecursionError)
    try:
        e_val = ast.literal_eval(e)
    except errors:
        return False
    # Đề hay ghi output chuỗi kèm nháy ("abc") trong khi print() in ra abc.
    if isinstance(e_val, str) and a == e_val:
        return True
    try:
        return ast.literal_eval(a) == e_val
    except errors:
        return False


@dataclass
class RunResult:
    ok: bool
    stdout: str
    stderr: str


def run_code(code: str, timeout: int = RUN_TIMEOUT, stdin: str | None = None) -> RunResult:
    """Chạy code trong tiến trình Python riêng, thư mục tạm, có timeout.

    stdin: nội dung giả làm người dùng gõ vào (None = không có gì để đọc).
    Lưu ý: code do model sinh ra chạy với quyền của bạn. Dùng --no-run nếu
    không muốn tự động chạy.
    """
    feed = {"stdin": subprocess.DEVNULL} if stdin is None else {"input": stdin}
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "solution.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            # -I bỏ qua biến môi trường PYTHON*, nên bật UTF-8 bằng -X utf8.
            proc = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", path],
                cwd=tmp,
                **feed,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return RunResult(False, "", f"Timeout sau {timeout}s (có thể bị lặp vô hạn hoặc chờ input()).")
    return RunResult(proc.returncode == 0, proc.stdout, proc.stderr.strip()[-2000:])


def check_code(
    code: str,
    expected: str | None,
    run: bool,
    cases: list[tuple[str, str]] | None = None,
    need_input: bool = False,
) -> str | None:
    """Trả về mô tả lỗi để gửi lại cho model, hoặc None nếu đạt.

    cases: các cặp (dữ liệu gõ vào, output mong muốn) khi chạy ở chế độ nhập từ bàn phím.
    need_input: code bắt buộc phải đọc dữ liệu bằng input().
    """
    err = syntax_error(code)
    if err:
        return f"Code bị lỗi cú pháp: {err}"
    if need_input and not READS_INPUT_RE.search(code):
        return (
            "Code đang gán cứng dữ liệu mẫu. Chương trình phải đọc dữ liệu từ bàn phím "
            "bằng input() rồi mới xử lý và in kết quả."
        )
    if not run:
        return None
    if cases:
        for typed, want in cases:
            shown = f"Gõ vào: {typed}" if "\n" not in typed else f"Gõ vào:\n{typed}"
            result = run_code(code, stdin=typed + "\n")
            if not result.ok:
                return f"Code chạy bị lỗi khi {shown[0].lower()}{shown[1:]}\n{result.stderr}"
            if not outputs_match(result.stdout, want):
                return (
                    "Code chạy được nhưng output sai.\n"
                    f"{shown}\n"
                    f"Output thực tế:\n{result.stdout.strip()}\n\n"
                    f"Output mong muốn:\n{want}"
                )
        return None
    result = run_code(code)
    if not result.ok:
        return f"Code chạy bị lỗi:\n{result.stderr}"
    if expected is not None and not outputs_match(result.stdout, expected):
        return (
            "Code chạy được nhưng output sai.\n"
            f"Output thực tế:\n{result.stdout.strip()}\n\n"
            f"Output mong muốn:\n{expected}"
        )
    return None


# =====================
# Backend
# =====================
def _prepare_llama_cpp_dlls(lib_dir: str | None) -> None:
    """Windows: cho llama-cpp-python tìm thấy DLL CUDA cài bằng pip.

    llama-cpp-python nạp DLL với winmode=0 nên chỉ tìm theo PATH,
    os.add_dll_directory() không có tác dụng.
    """
    if sys.platform != "win32":
        return
    dirs = glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin"))
    if lib_dir:
        dirs.append(lib_dir)
        os.environ["LLAMA_CPP_LIB_PATH"] = lib_dir
    if dirs:
        os.environ["PATH"] = os.pathsep.join(dirs + [os.environ.get("PATH", "")])
    if lib_dir:
        # Bản build llama.cpp chính thức tách backend (CPU theo từng đời chip, CUDA)
        # thành DLL riêng, cần nạp trước khi tạo model.
        import ctypes

        ggml = ctypes.CDLL(os.path.join(lib_dir, "ggml.dll"))
        ggml.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
        ggml.ggml_backend_load_all_from_path(lib_dir.encode())


class LlamaCppBackend:
    def __init__(self, model_path: str, n_ctx: int, gpu_layers: int, lib_dir: str | None):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Không tìm thấy model: {model_path}")
        with open(model_path, "rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(
                    f"{model_path} không phải file GGUF (có thể mới là con trỏ Git LFS, "
                    "hãy tải model thật về)."
                )
        _prepare_llama_cpp_dlls(lib_dir)
        try:
            from llama_cpp import Llama
        except ImportError as e:
            raise RuntimeError("Chưa cài llama-cpp-python. Xem README.md phần Cài đặt.") from e
        self.llm = Llama(model_path=model_path, n_ctx=n_ctx, n_gpu_layers=gpu_layers, verbose=False)

    def chat(self, messages: list[dict], temperature: float, max_tokens: int) -> str:
        out = self.llm.create_chat_completion(
            messages=messages, temperature=temperature, max_tokens=max_tokens
        )
        return out["choices"][0]["message"]["content"] or ""


class OpenAICompatBackend:
    """Gọi /chat/completions của server local (llama-server, LM Studio, Ollama...)."""

    def __init__(self, base_url: str, model: str):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model

    def chat(self, messages: list[dict], temperature: float, max_tokens: int) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.url, data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.load(resp)
        return data["choices"][0]["message"]["content"] or ""


# =====================
# Vòng sinh code + tự sửa
# =====================
def solve(backend, question: str, args) -> str:
    user = question.strip()
    if not args.fixed:
        # Chương trình đọc từ bàn phím: kiểm tra bằng cách gõ từng ví dụ vào.
        cases = parse_test_cases(question)
        expected = None
        run = not args.no_run and bool(cases)  # không có ví dụ thì không có gì để gõ vào
        system = SYSTEM_PROMPT_STDIN
        if cases:
            user += "\n\n" + describe_cases(cases)
        if not cases:
            print("[cảnh báo] Đề không có 'Example input:' / 'Example output:' nên code sinh ra "
                  "chỉ được kiểm tra cú pháp, không chạy thử.", file=sys.stderr)
        elif args.verbose:
            print(f"[{len(cases)} ví dụ để kiểm tra]", file=sys.stderr)
    else:
        cases = []
        expected = parse_expected_output(question)
        run = not args.no_run
        system = SYSTEM_PROMPT
    need_input = not args.fixed
    base = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    messages = list(base)
    code = ""
    tries = 0

    # Giai đoạn 1: sinh rồi tự sửa dựa trên lỗi/output sai.
    for _ in range(MAX_FIX_ATTEMPTS + 1):
        raw = backend.chat(messages, args.temperature, args.max_tokens)
        prev, code = code, clean_code(extract_python_code(raw))
        tries += 1
        problem = check_code(code, expected, run, cases, need_input)
        if problem is None:
            if args.verbose:
                print(f"[ok sau {tries} lần sinh]", file=sys.stderr)
            return code
        if args.verbose:
            print(f"[lần {tries}] {problem}", file=sys.stderr)
        if code == prev:
            # Model trả lại y nguyên code cũ: sửa tiếp vô ích, chuyển sang sinh mới.
            break
        messages += [
            {"role": "assistant", "content": raw},
            {
                "role": "user",
                "content": f"{problem}\n\nPhân tích ngắn vì sao sai, rồi trả lại toàn bộ code Python.",
            },
        ]

    # Giai đoạn 2: sinh lời giải mới từ đầu với temperature cao, lấy bản đầu tiên đạt.
    for _ in range(args.samples):
        raw = backend.chat(base, SAMPLE_TEMPERATURE, args.max_tokens)
        code = clean_code(extract_python_code(raw))
        tries += 1
        problem = check_code(code, expected, run, cases, need_input)
        if problem is None:
            if args.verbose:
                print(f"[ok sau {tries} lần sinh]", file=sys.stderr)
            return code
        if args.verbose:
            print(f"[lần {tries}, sinh mới] {problem}", file=sys.stderr)

    print("[cảnh báo] Chưa qua được kiểm tra sau khi sửa, đây là bản cuối:", file=sys.stderr)
    return code


def read_question_interactive() -> str | None:
    print("\nNhập đề (kết thúc bằng một dòng trống, gõ 'exit' để thoát):")
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            return "\n".join(lines) if lines else None
        if not lines and line.strip().lower() in {"exit", "quit"}:
            return None
        if not line.strip() and lines:
            return "\n".join(lines)
        if line.strip():
            lines.append(line)


def default_model() -> str:
    for name in PREFERRED_MODELS:
        if os.path.exists(os.path.join(BASE_DIR, name)):
            return name
    return PREFERRED_MODELS[-1]


def default_lib_dir() -> str | None:
    if os.environ.get("CUBE_LLAMA_LIB_DIR"):
        return os.environ["CUBE_LLAMA_LIB_DIR"]
    return BUNDLED_LIB_DIR if os.path.exists(os.path.join(BUNDLED_LIB_DIR, "llama.dll")) else None


def reexec_in_venv() -> None:
    """Chạy bằng python nào cũng được: tự chuyển sang python trong .venv của repo."""
    if not os.path.exists(VENV_PYTHON):
        return
    if os.path.normcase(os.path.abspath(sys.prefix)) == os.path.normcase(os.path.join(BASE_DIR, ".venv")):
        return
    sys.exit(subprocess.call([VENV_PYTHON, os.path.abspath(__file__), *sys.argv[1:]]))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Cube-Python: sinh code Python bằng LLM local.")
    p.add_argument("question", nargs="?", help="Đề bài (bỏ trống để đọc đề từ file, mặc định de_mau.txt).")
    p.add_argument("-f", "--file", default=DEFAULT_QUESTION_FILE,
                   help="Đọc đề bài từ file text (mặc định: de_mau.txt).")
    p.add_argument("-i", "--interactive", action="store_true",
                   help="Chế độ hỏi liên tục: gõ đề trực tiếp thay vì đọc file.")
    p.add_argument("--backend", choices=["llama", "server"], default="llama")
    p.add_argument("-m", "--model", default=default_model(),
                   help="File GGUF (backend llama) hoặc tên model (backend server).")
    p.add_argument("--url", default="http://127.0.0.1:8080/v1", help="Base URL cho backend server.")
    p.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    p.add_argument("--gpu-layers", type=int, default=DEFAULT_GPU_LAYERS)
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--samples", type=int, default=DEFAULT_SAMPLES,
                   help="Số lời giải sinh mới khi tự sửa không được (0 = tắt).")
    p.add_argument("--lib-dir", default=default_lib_dir(),
                   help="Thư mục DLL llama.cpp thay cho bản đi kèm wheel "
                        "(mặc định: runtime/llama-b12387 nếu có).")
    p.add_argument("--fixed", action="store_true",
                   help="Kiểu cũ: gán cứng Input mẫu vào code thay vì đọc từ bàn phím bằng input().")
    p.add_argument("--no-run", action="store_true", help="Không tự chạy thử code sinh ra.")
    p.add_argument("-v", "--verbose", action="store_true", help="In quá trình tự sửa ra stderr.")
    return p


def main() -> None:
    reexec_in_venv()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()

    if args.backend == "llama":
        model_path = args.model if os.path.isabs(args.model) else os.path.join(BASE_DIR, args.model)
        print(f"[đang nạp {os.path.basename(model_path)}...]", file=sys.stderr)
        backend = LlamaCppBackend(model_path, args.ctx, args.gpu_layers, args.lib_dir)
    else:
        backend = OpenAICompatBackend(args.url, args.model)

    if args.interactive:
        while (question := read_question_interactive()) is not None:
            print("\n" + solve(backend, question, args))
    elif args.question:
        print(solve(backend, args.question, args))
    else:
        with open(args.file, encoding="utf-8") as f:
            print(solve(backend, f.read(), args))


if __name__ == "__main__":
    main()
