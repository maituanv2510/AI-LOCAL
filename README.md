---
license: other
tags:
  - llm
  - gguf
  - qwen2
  - llama-cpp
  - python
  - code
  - code-assistant
  - local-inference
pipeline_tag: text-generation
language:
  - en
  - vi
---

# Cube-Python — Trợ lý viết code Python chạy LLM local

Nhập đề bài Python (tiếng Việt/Anh), model GGUF chạy trên máy sinh ra code,
rồi **tự chạy thử và so với "Desired Output"** của đề; sai thì tự sửa.

File chính: `cube.py` (v3). `app.py`, `appv2.py` là bản demo cũ, giữ lại để so sánh.

## Model

| File | Thực chất | Ghi chú |
|---|---|---|
| `Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf` (4.7 GB, tải thêm) | Qwen2.5-Coder-7B-Instruct Q4_K_M ([bartowski](https://huggingface.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF)) | Mặc định nếu có. Giấy phép Apache 2.0 |
| `Cube-Python_v2.gguf` (2.6 GB) | Qwen2.5-Coder-3B-Instruct Q6_K_L ([bartowski](https://huggingface.co/bartowski/Qwen2.5-Coder-3B-Instruct-GGUF)) | Dự phòng, nhẹ hơn. Giấy phép *qwen-research* |
| `Cube-Python.gguf` (5.5 GB) | CodeLlama-7B-**Python** Q6_K ([TheBloke](https://huggingface.co/TheBloke/CodeLlama-7B-Python-GGUF)) | Model *base*, không theo chỉ dẫn tốt. Không khuyến nghị. Giấy phép Llama 2 |

Cả hai là bản lượng tử hoá công khai, chưa được fine-tune thêm.

**Khuyến nghị nâng cấp** (GPU 6 GB VRAM như GTX 1660 Super):
[Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf](https://huggingface.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf) (4.7 GB),
code tốt hơn rõ so với bản 3B. Tải về cùng thư mục rồi chạy với `-m Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf`.

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
python -m unittest test_cube    # test phần logic, không cần model
```

> Repo clone bằng `git clone` có thể chỉ tải về file con trỏ Git LFS (vài trăm byte)
> cho `Cube-Python.gguf`. `cube.py` sẽ báo lỗi rõ ràng trong trường hợp đó; tải file thật qua
> `https://huggingface.co/NguyenDinhHieu/Cube-Python-1.0/resolve/main/Cube-Python.gguf`.

### Lỗi `Windows Error 0xc000001d` (illegal instruction)

Wheel CUDA dựng sẵn được build với tối ưu theo CPU của máy build (AVX-512), nên crash
trên CPU không có AVX-512 (ví dụ Intel Core thế hệ 12 dòng phổ thông). Hai cách xử lý:

1. Dùng thư viện từ bản release chính thức của llama.cpp, **cùng commit** với
   llama-cpp-python đang cài (0.3.37 ↔ `b12387`): giải nén
   `llama-b12387-bin-win-cuda-12.4-x64.zip` vào `runtime/llama-b12387` rồi chạy với
   `--lib-dir runtime/llama-b12387` (hoặc đặt biến môi trường `CUBE_LLAMA_LIB_DIR`).
   Bản này có DLL CPU riêng cho từng đời chip và tự chọn bản phù hợp.
2. Build từ source cho đúng máy (cần CUDA Toolkit 12.x + Visual Studio C++):
   `set CMAKE_ARGS=-DGGML_CUDA=on -DGGML_NATIVE=on` rồi `pip install llama-cpp-python --no-binary llama-cpp-python`.

## Chạy

```bash
python cube.py "Đếm tần suất mỗi từ trong một câu"   # một đề
python cube.py -f de_bai.txt -v                     # đề trong file, in quá trình tự sửa
python cube.py                                      # hỏi liên tục, kết thúc đề bằng dòng trống
```

Đề có dạng `Input: ... Desired Output: ...` sẽ được kiểm tra tự động:

```
Write a Python program that extracts all email addresses from a given text.
Input:
A text: "Contact us at support@nlp.com or info@textprocessing.ai for more details."
Desired Output:
['support@nlp.com', 'info@textprocessing.ai']
```

### Tuỳ chọn

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `-m/--model` | `Cube-Python_v2.gguf` | File GGUF (hoặc tên model khi dùng `--backend server`) |
| `--gpu-layers` | `-1` | `-1` đẩy hết lên GPU, `0` chỉ CPU, số khác = số layer lên GPU |
| `--ctx` | `8192` | Độ dài ngữ cảnh |
| `--temperature` | `0.1` | Thấp = ổn định hơn |
| `--max-tokens` | `1024` | Giới hạn độ dài câu trả lời |
| `--no-run` | tắt | Không tự chạy code sinh ra (chỉ kiểm tra cú pháp) |
| `--backend server --url ...` | `llama` | Gọi API tương thích OpenAI (llama-server, LM Studio, Ollama: `http://127.0.0.1:11434/v1`) |
| `--lib-dir` | | Thư mục DLL llama.cpp thay thế (xem phần lỗi ở trên) |

> **An toàn:** chế độ tự kiểm tra *chạy* code do model sinh ra trên máy bạn
> (tiến trình riêng, thư mục tạm, timeout 10 giây). Dùng `--no-run` nếu không muốn.

## So với bản cũ

| | `app.py` / `appv2.py` | `cube.py` |
|---|---|---|
| Prompt | Ép `[INST]` (định dạng Llama-2) cho mọi model | Chat template đúng của từng model |
| Runtime | `ctransformers` (ngừng phát triển, không hỗ trợ qwen2) / `GPT4All` (bỏ qua cấu hình GPU, ctx) | `llama-cpp-python` hoặc server tương thích OpenAI |
| Kiểm tra | Chỉ cú pháp | Cú pháp + chạy thử + so output, tự sửa |
| Nhập đề | Sửa biến trong code | CLI, file, REPL |

## Credits

Qwen2.5-Coder (Alibaba Qwen), CodeLlama (Meta), llama.cpp, llama-cpp-python.
