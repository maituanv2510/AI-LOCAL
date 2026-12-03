"""Cube-Python v3: trợ lý viết code Python chạy LLM local (GGUF).

Điểm mới so với app.py / appv2.py:
- Dùng đúng chat template của model (Qwen/ChatML, Llama...) thay vì ép [INST].
- Hai backend: chạy model trong tiến trình (llama-cpp-python) hoặc gọi API
  tương thích OpenAI (llama-server, LM Studio, Ollama...).
- Tự kiểm tra: chạy thử code sinh ra, so với "Desired Output" trong đề,
  sai thì gửi lỗi lại cho model sửa.
- CLI + chế độ hỏi liên tục (REPL).

Ví dụ:
    python cube.py "Đếm số từ trong một câu"
    python cube.py -f de_bai.txt
    python cube.py                      # REPL, nhập đề, kết thúc bằng dòng trống
    python cube.py --backend server --url http://127.0.0.1:8080/v1
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(BASE_DIR, ".venv", "Scripts" if sys.platform == "win32" else "bin",
                           "python.exe" if sys.platform == "win32" else "python")
BUNDLED_LIB_DIR = os.path.join(BASE_DIR, "runtime", "llama-b12387")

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
RUN_TIMEOUT = 10  # giây cho mỗi lần chạy thử code

SYSTEM_PROMPT = """Bạn là trợ lý lập trình Python cho môn Xử lý ngôn ngữ tự nhiên (NLP).
Quy tắc:
- Chỉ trả lời bằng MỘT khối code Python hoàn chỉnh, chạy được ngay, không giải thích.
- Nếu đề có phần Input mẫu, gán trực tiếp dữ liệu mẫu vào biến trong code (KHÔNG dùng input()).
- In kết quả bằng print() đúng định dạng của "Desired Output" (nếu có).
- Ưu tiên thư viện chuẩn (re, string, collections); chỉ dùng nltk/spaCy khi đề yêu cầu.
- Máy đã có sẵn: nltk (đủ dữ liệu, KHÔNG gọi nltk.download), spacy với model en_core_web_sm,
  scikit-learn, numpy, pandas."""

FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n?([\s\S]*?)```", re.IGNORECASE)
EXPECTED_RE = re.compile(
    r"(?:desired|expected)\s+output\s*:?[ \t]*\n?([\s\S]+)$", re.IGNORECASE
)


# =====================
# Xử lý đề bài và code
# =====================
def extract_python_code(text: str) -> str:
    """Lấy khối code dài nhất trong markdown; không có fence thì trả nguyên văn."""
    blocks = FENCE_RE.findall(text or "")
    if blocks:
        return max(blocks, key=len).strip()
    return (text or "").strip()


def parse_expected_output(question: str) -> str | None:
    """Tách phần 'Desired Output:' / 'Expected Output:' ở cuối đề (nếu có)."""
    m = EXPECTED_RE.search(question)
    if not m:
        return None
    expected = m.group(1).strip()
    return expected or None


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
    try:
        return ast.literal_eval(a) == ast.literal_eval(e)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return False


@dataclass
class RunResult:
    ok: bool
    stdout: str
    stderr: str


def run_code(code: str, timeout: int = RUN_TIMEOUT) -> RunResult:
    """Chạy code trong tiến trình Python riêng, thư mục tạm, có timeout.

    Lưu ý: code do model sinh ra chạy với quyền của bạn. Dùng --no-run nếu
    không muốn tự động chạy.
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "solution.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            # -I bỏ qua biến môi trường PYTHON*, nên bật UTF-8 bằng -X utf8.
            proc = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", path],
                cwd=tmp,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return RunResult(False, "", f"Timeout sau {timeout}s (có thể bị lặp vô hạn hoặc chờ input()).")
    return RunResult(proc.returncode == 0, proc.stdout, proc.stderr.strip()[-2000:])


def check_code(code: str, expected: str | None, run: bool) -> str | None:
    """Trả về mô tả lỗi để gửi lại cho model, hoặc None nếu đạt."""
    err = syntax_error(code)
    if err:
        return f"Code bị lỗi cú pháp: {err}"
    if not run:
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
    expected = parse_expected_output(question)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]
    code = ""
    for attempt in range(MAX_FIX_ATTEMPTS + 1):
        raw = backend.chat(messages, args.temperature, args.max_tokens)
        code = extract_python_code(raw)
        problem = check_code(code, expected, run=not args.no_run)
        if problem is None:
            if args.verbose:
                print(f"[ok sau {attempt + 1} lần sinh]", file=sys.stderr)
            return code
        if args.verbose:
            print(f"[lần {attempt + 1}] {problem}", file=sys.stderr)
        messages += [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": f"{problem}\n\nHãy sửa và trả lại toàn bộ code Python."},
        ]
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
    p.add_argument("question", nargs="?", help="Đề bài (bỏ trống để vào chế độ hỏi liên tục).")
    p.add_argument("-f", "--file", help="Đọc đề bài từ file text.")
    p.add_argument("--backend", choices=["llama", "server"], default="llama")
    p.add_argument("-m", "--model", default=default_model(),
                   help="File GGUF (backend llama) hoặc tên model (backend server).")
    p.add_argument("--url", default="http://127.0.0.1:8080/v1", help="Base URL cho backend server.")
    p.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    p.add_argument("--gpu-layers", type=int, default=DEFAULT_GPU_LAYERS)
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--lib-dir", default=default_lib_dir(),
                   help="Thư mục DLL llama.cpp thay cho bản đi kèm wheel "
                        "(mặc định: runtime/llama-b12387 nếu có).")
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

    if args.file:
        with open(args.file, encoding="utf-8") as f:
            print(solve(backend, f.read(), args))
    elif args.question:
        print(solve(backend, args.question, args))
    else:
        while (question := read_question_interactive()) is not None:
            print("\n" + solve(backend, question, args))


if __name__ == "__main__":
    main()
