# Cube-Python — hand-off cho phiên Claude mới

Repo trên GitHub **chỉ có code**. Model GGUF, `runtime/`, `.venv/` không nằm trong git
(quá giới hạn 2 GB/file của GitHub hoặc nằm trong `.gitignore`). Sau khi clone, cần tải lại
những thứ dưới đây trước khi chạy `cube.py`. Chi tiết người dùng đọc trong `HUONG_DAN.md`.

**Đọc `HANDOFF.md` trước**: trạng thái phiên gần nhất, luồng làm việc của người dùng
(`de_mau.txt` → `cube.py` → dán vào `test.py`), và cấu hình cho PC GTX 1660 Super 6 GB.

## Checklist setup sau khi clone (Windows)

1. **Môi trường ảo + thư viện** (Python 3.10+):
   ```bat
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
   ```
   Bản đã chạy ổn: `llama_cpp_python 0.3.37`, `nltk 3.10.4`, `spacy 3.8.18`.

2. **Runtime llama.cpp chính thức** (bắt buộc với CPU không có AVX-512, như Ryzen/Intel phổ thông;
   nếu thiếu sẽ gặp lỗi `0xc000001d`). Phải **cùng commit** với llama-cpp-python 0.3.37 ↔ `b12387`:
   - Tải https://github.com/ggml-org/llama.cpp/releases/download/b12387/llama-b12387-bin-win-cuda-12.4-x64.zip
   - Giải nén vào `runtime\llama-b12387\` (phải có `llama.dll`, `ggml.dll`, `ggml-cuda.dll`).
   `cube.py` tự dùng thư mục này (`BUNDLED_LIB_DIR`).

3. **Model GGUF** — đặt ở thư mục gốc repo, `cube.py` tự chọn theo `PREFERRED_MODELS`:
   | File | Link | Ghi chú |
   |---|---|---|
   | `Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf` (4.7 GB) | https://huggingface.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf | Mặc định, cần ~5.5 GB VRAM nếu đẩy hết lên GPU |
   | `Cube-Python_v2.gguf` (2.6 GB) | https://huggingface.co/NguyenDinhHieu/Cube-Python-1.0/resolve/main/Cube-Python_v2.gguf | Qwen2.5-Coder-3B Q6_K_L, vừa GPU 4 GB |
   | `Cube-Python.gguf` (5.5 GB) | https://huggingface.co/NguyenDinhHieu/Cube-Python-1.0/resolve/main/Cube-Python.gguf | CodeLlama base, không khuyến nghị — bỏ qua |

   Chỉ cần một trong hai file đầu. Kiểm tra file tải về là file thật (vài GB), không phải con trỏ LFS.

4. **Dữ liệu NLP** (code sinh ra có thể dùng; system prompt hứa máy đã có sẵn):
   ```bat
   .venv\Scripts\python -c "import nltk; [nltk.download(p) for p in ['punkt','punkt_tab','stopwords','wordnet','averaged_perceptron_tagger_eng']]"
   .venv\Scripts\python -m spacy download en_core_web_sm
   ```

5. **Kiểm tra**:
   ```bat
   .venv\Scripts\python -m unittest test_cube
   .venv\Scripts\python cube.py -f de_mau.txt -v
   ```

## Lưu ý phần cứng

Runtime b12387 (CUDA 12.4) cần **driver NVIDIA ≥ 551.61**. Driver cũ hơn → log báo
`CUDA driver version is insufficient` và llama.cpp lặng lẽ chạy bằng CPU (vẫn ra kết quả, chỉ chậm).

`cube.py` mặc định `--gpu-layers -1 --ctx 8192` với model 7B → cần >5 GB VRAM.
GPU ít VRAM hơn (vd 4 GB): dùng `-m Cube-Python_v2.gguf`, hoặc 7B với
`--gpu-layers 16..20 --ctx 4096`. Lỗi CUDA out of memory → nghi VRAM trước tiên (`nvidia-smi`).

## Code

- File chính: `cube.py` (v3). `app.py`, `appv2.py` là bản cũ, chỉ để so sánh.
- Test logic (không cần model): `test_cube.py`.
- Người dùng muốn trả lời bằng tiếng Việt.
