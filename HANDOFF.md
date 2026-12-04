# Hand-off phiên 2026-12-04: chuyển sang PC mới

Đọc file này cùng `CLAUDE.md` (checklist setup) và `HUONG_DAN.md` (hướng dẫn người dùng).

## 1. Trạng thái repo

- Code nằm ở nhánh **`keyboard-input-examples`** (commit `d01019e` và commit chứa file này),
  **chưa merge vào `main`**. Trên PC mới:
  ```bat
  git clone https://github.com/maituanv2510/AI-LOCAL
  cd AI-LOCAL
  git checkout keyboard-input-examples
  ```
  (Nếu đã merge vào `main` thì chỉ cần `git pull` ở `main`.)
- `.venv\`, `runtime\`, file `*.gguf` không nằm trong git, phải cài/tải lại (mục 4).
- 25 test trong `test_cube.py` chạy qua; đã chạy thật bằng `Cube-Python_v2.gguf` trên laptop
  (RTX 3050 Laptop 4 GB), đề IPv4 và đề sentence case đều đúng sau 1 lần sinh.

## 2. Người dùng làm việc thế nào

1. Ghi đề vào `de_mau.txt`. Phần requirement giữ form cố định của đề thi, `Input:` /
   `Desired Output:` ở đó chỉ **mô tả định dạng**. Ví dụ cụ thể **luôn có**, ghi thêm phía dưới:
   ```
   Example:
   Input: "nATURAL LANGUAGE PROCESSING is FUN."
   Output: "Natural language processing is fun."
   ```
   (hoặc `Example input:` / `Example output:`; nhiều ví dụ thì `Example 1:`, `Example 2:`...)
2. Chạy `python cube.py -v`. Không tham số thì đọc đề từ `de_mau.txt`, **không cần gõ gì**.
3. Code in ra stdout: **không comment, không docstring**, đọc dữ liệu bằng `input()` không kèm
   chuỗi gợi ý. Người dùng dán vào `test.py`, chạy `python test.py` rồi tự gõ dữ liệu.

## 3. Những gì đã làm ở phiên này (trong `cube.py`)

| Tính năng | Hàm / cờ |
|---|---|
| Mặc định sinh code đọc `input()`, prompt `SYSTEM_PROMPT_STDIN`; kiểu cũ gán cứng: `--fixed` | `solve`, `INPUT_RULE_STDIN` |
| Tách ví dụ cụ thể (2 kiểu ghi, nhiều dòng) khỏi phần mô tả | `parse_examples`, `EXAMPLE_LABEL_RE`, `EXAMPLE_HEADER_RE`, `PLAIN_LABEL_RE` |
| Không có Example: dùng `Input:`/`Desired output:` chỉ khi Input là dữ liệu cụ thể | `parse_test_cases`, `_looks_concrete` |
| Ví dụ được nhắc lại cho model trong tin nhắn user | `describe_cases` |
| Tự gõ từng Example input vào code (stdin), so output; code không có `input()` thì báo "gán cứng" | `check_code(..., cases, need_input)`, `run_code(stdin=...)` |
| Bỏ comment/docstring, bỏ chuỗi gợi ý `input("...")` → `input()` | `clean_code`, `strip_comments`, `drop_input_prompts` |
| So output chấp nhận `"abc"` (có nháy) trong đề = `abc` in ra | `outputs_match` |
| Sửa không được (hoặc model trả y nguyên code) thì sinh mới ở temperature 0.8 | `--samples` (mặc định 4), `SAMPLE_TEMPERATURE` |
| Model phân tích đề ngắn trước khi viết code | `SYSTEM_PROMPT_TEMPLATE` |
| Không tham số → đọc `de_mau.txt`; gõ đề trực tiếp → `-i` | `main`, `DEFAULT_QUESTION_FILE` |

Bài học: model 3B hay bỏ qua quy tắc trong prompt (vd luôn viết `input("Enter a string: ")`),
nên những gì xử lý được bằng code thì làm hậu kỳ, không trông vào prompt.

## 4. Setup trên PC mới

Cấu hình: **i5-12400F, 16 GB RAM, GTX 1660 Super 6 GB VRAM** (Turing, compute 7.5, không có tensor core).

1. Làm theo checklist trong `CLAUDE.md` (venv + requirements, runtime `llama-b12387`, dữ liệu nltk/spaCy).
   - **i5-12400F không có AVX-512 → bắt buộc có `runtime\llama-b12387\`**, thiếu sẽ lỗi `0xc000001d`.
   - Driver NVIDIA phải **≥ 551.61** (kiểm tra bằng `nvidia-smi`). Driver cũ thì llama.cpp lặng lẽ
     chạy bằng CPU. Laptop cũ dùng driver 621.47.
2. **Model: dùng `Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf` (4.7 GB)**, tốt hơn hẳn bản 3B. `cube.py` tự
   ưu tiên file này nếu có trong thư mục gốc. Có thể chép thêm `Cube-Python_v2.gguf` (2.6 GB) từ
   laptop qua USB làm bản dự phòng.
3. VRAM 6 GB khá sát với 7B (khoảng 4.7 GB trọng số + KV cache). 12400F không có GPU tích hợp nên
   Windows cũng chiếm một ít VRAM của 1660 Super. Thử theo thứ tự, gặp `out of memory` thì xuống bước sau:
   ```bat
   python cube.py -v                              :: mặc định --gpu-layers -1 --ctx 8192
   python cube.py -v --ctx 4096                   :: giảm KV cache
   python cube.py -v --ctx 4096 --gpu-layers 24   :: để vài layer chạy CPU
   ```
   Cấu hình chạy được nên ghi vào `DEFAULT_CTX` / `DEFAULT_GPU_LAYERS` trong `cube.py`, hoặc ghi chú
   lại trong `CLAUDE.md`. Model 7B chưa từng được chạy thật (laptop chỉ có 4 GB), cần kiểm tra lần đầu.
   Tốc độ để so sánh: laptop RTX 3050 4 GB + `Cube-Python_v2.gguf` (3B) đo được **~35 token/s**,
   mỗi lần sinh khoảng 5–6 s. Ước tính (chưa đo) 1660 Super + 7B nằm hết trên GPU: 25–35 token/s;
   nếu phải để vài layer chạy CPU thì chỉ còn 10–15 token/s.
4. Kiểm tra:
   ```bat
   .venv\Scripts\python -m unittest test_cube
   .venv\Scripts\python cube.py -v
   ```

## 5. Còn tồn đọng / ý tưởng tiếp theo

- Merge nhánh `keyboard-input-examples` vào `main` (người dùng chưa quyết định PR hay merge thẳng).
- Chế độ `-i` kết thúc đề ở dòng trống đầu tiên, nên đề có dòng trống giữa các Example sẽ bị
  cắt. Khuyên dùng `de_mau.txt`.
- Mỗi Example input chỉ đưa vào đúng số dòng đã ghi: code gọi `input()` nhiều hơn sẽ gặp `EOFError`.
- Có thể thêm cờ ghi thẳng code ra `test.py` (`-o test.py`) để khỏi phải dán tay. Chưa làm, chờ người dùng muốn.
- `app.py`, `appv2.py` là bản cũ, không dùng.
