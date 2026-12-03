# Hướng dẫn chạy Cube-Python

Tất cả lệnh bên dưới chạy trong **PowerShell** hoặc **Command Prompt**, tại thư mục repo:

```bat
cd F:\NLP301c\Cube-Python-1.0
```

---

## 1. Cài đặt (làm một lần, cần mạng)

> Trên máy hiện tại đã làm xong toàn bộ mục 1 (kể cả model 7B, dữ liệu NLTK, spaCy). Nhảy thẳng tới mục 2.

### 1.1. Tạo môi trường ảo

```bat
python -m venv .venv
```

### 1.2. Cài thư viện

```bat
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
```

### 1.3. Tải thư viện llama.cpp chính thức (sửa lỗi `0xc000001d`)

Wheel `llama-cpp-python` dựng sẵn bị crash trên CPU không có AVX-512 (ví dụ i5-12400F).
Dùng bản release chính thức của llama.cpp **cùng phiên bản** (b12387 ↔ llama-cpp-python 0.3.37):

1. Tải: https://github.com/ggml-org/llama.cpp/releases/download/b12387/llama-b12387-bin-win-cuda-12.4-x64.zip
2. Giải nén vào `runtime\llama-b12387\` (trong thư mục đó phải có `llama.dll`, `ggml.dll`, `ggml-cuda.dll`...).

### 1.4. Kiểm tra cài đặt

```bat
.venv\Scripts\python -m unittest test_cube
```

Thấy `OK` ở cuối là phần logic chạy đúng (bước này chưa dùng tới model).

### 1.5. (Tuỳ chọn) Tải dữ liệu NLTK để dùng offline

Nếu đề bài dùng `nltk`, tải trước dữ liệu khi còn mạng:

```bat
.venv\Scripts\python -m pip install nltk
.venv\Scripts\python -c "import nltk; [nltk.download(p) for p in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'averaged_perceptron_tagger_eng']]"
```

---

## 2. Chạy (không cần mạng)

`cube.py` tự lo phần còn lại:
- chạy bằng `python` nào cũng được, nó tự chuyển sang `.venv` của repo;
- tự dùng thư viện trong `runtime\llama-b12387`;
- tự chọn model tốt nhất đang có: `Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf`, không có thì `Cube-Python_v2.gguf`.

### Cách 1: Chế độ hỏi liên tục (khuyên dùng)

Model chỉ nạp **một lần**, các câu sau trả lời nhanh hơn nhiều.

```bat
python cube.py -v
```

- Dán đề bài (nhiều dòng cũng được).
- Nhấn **Enter ở một dòng trống** để gửi.
- Gõ `exit` để thoát.

### Cách 2: Hỏi một câu

```bat
python cube.py "Viết hàm đếm số nguyên âm trong một chuỗi"
```

### Cách 3: Đề bài trong file

Tạo file `de_bai.txt` (lưu dạng UTF-8):

```
Write a Python program that takes a sentence as input and removes all punctuation marks from it.
Input:
A sentence: "Hello! This is a NLP practical exam, isn't it?"
Desired Output:
Hello This is a NLP practical exam isnt it
```

Rồi chạy:

```bat
python cube.py -f de_bai.txt -v
```

Khi đề có dòng `Desired Output:`, chương trình sẽ **tự chạy code và so kết quả**; sai thì tự
sửa (tối đa 2 lần). Cờ `-v` in quá trình này ra màn hình.

---

## 3. Tuỳ chỉnh thường dùng

| Muốn... | Thêm vào lệnh |
|---|---|
| Dùng model khác | `-m Ten-Model.gguf` |
| Chạy chỉ bằng CPU | `--gpu-layers 0` |
| Hết VRAM (lỗi out of memory) | `--gpu-layers 20` (giảm dần tới khi chạy được) |
| Câu trả lời dài hơn | `--max-tokens 2048` |
| Không tự chạy code sinh ra | `--no-run` |

### Nâng cấp model (khuyên dùng)

Đã tải sẵn. Nếu cài trên máy khác, tải [Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf](https://huggingface.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf)
(4.7 GB) vào thư mục repo; `cube.py` tự dùng nó. Muốn quay về model 3B:

```bat
python cube.py -m Cube-Python_v2.gguf -v
```

Model 3B nhẹ và nhanh hơn, nhưng code kém hơn 7B.

---

## 4. Cách chạy khác: qua server local

Nếu cách ở mục 2 không chạy được, dùng `llama-server.exe` có sẵn trong `runtime\llama-b12387\`.

Cửa sổ 1 — bật server (để nguyên cửa sổ này):

```bat
runtime\llama-b12387\llama-server.exe -m Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf -ngl 99 -c 8192 --host 127.0.0.1 --port 8080
```

Cửa sổ 2 — hỏi:

```bat
python cube.py --backend server -v
```

Server chỉ nghe trên `127.0.0.1` (chính máy này), không cần mạng. Tắt bằng `Ctrl+C` ở cửa sổ 1.

---

## 5. Gặp lỗi

| Lỗi | Nguyên nhân / cách xử lý |
|---|---|
| `Windows Error 0xc000001d` | Thiếu thư mục `runtime\llama-b12387` (bước 1.3), hoặc chỉ định thư mục khác bằng `--lib-dir` |
| `... không phải file GGUF (có thể mới là con trỏ Git LFS ...)` | File model chưa tải thật. Tải lại từ Hugging Face (link trong README) |
| `Không tìm thấy model` | Sai tên file ở `-m`, hoặc file không nằm trong thư mục repo |
| `Could not find module ... llama.dll` | Thiếu DLL CUDA. Chạy lại bước 1.2 |
| Out of memory / CUDA error | Giảm `--gpu-layers`, hoặc giảm `--ctx 4096` |
| `[cảnh báo] Chưa qua được kiểm tra...` | Model chưa ra đúng output sau 2 lần sửa. Thử diễn đạt đề rõ hơn, hoặc tăng `--max-tokens` |
| `Timeout sau 10s` | Code sinh ra bị lặp vô hạn hoặc gọi `input()`. Model sẽ tự sửa; nếu vẫn lỗi, ghi rõ trong đề "không dùng input()" |
| Chữ tiếng Việt bị lỗi trong file đề | Lưu file đề dạng **UTF-8** |
