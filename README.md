# 📝 Vietnamese Vocabulary Suggestion Web Application

Đây là ứng dụng gợi ý từ thay thế tiếng Việt theo ngữ cảnh, được xây dựng bằng Flask. Hệ thống nhận đầu vào gồm câu văn, từ mục tiêu và từ loại, sau đó chọn nghĩa phù hợp của từ trong ngữ cảnh và xếp hạng các ứng viên thay thế phù hợp nhất.

Hệ thống sử dụng hai mô hình reranker: Task A để chọn nghĩa phù hợp và Task B để xếp hạng ứng viên thay thế. Ngoài nguồn ứng viên chính từ gold seed, ứng dụng có thể sử dụng Gemini API như một cơ chế fallback khi nguồn ứng viên chưa đủ bao phủ ngữ cảnh.

## 🏗️ Kiến trúc Công nghệ

* Backend: Flask, Python 3.10+
* Frontend: HTML5, CSS, Vanilla JavaScript
* Task A Reranker: chọn nghĩa phù hợp của từ mục tiêu theo ngữ cảnh
* Task B Reranker: xếp hạng ứng viên thay thế
* Model Framework: `sentence-transformers`, `transformers`, `torch`
* Candidate Source: Gold seed / `taskB_ranking_all.jsonl`
* Knowledge Base: `kb_gold_uid.jsonl`
* LLM Fallback: Gemini API

## ⚙️ Quy trình hoạt động

### Bước 1: Nhận đầu vào

Người dùng nhập câu văn, từ mục tiêu, từ loại và số lượng gợi ý cần trả về.

Ví dụ:

```text
Câu: Bài hát này rất hay.
Từ mục tiêu: hay
Từ loại: adj
Top-k: 5
```

### Bước 2: Chọn nghĩa bằng Task A

Task A reranker chọn nghĩa phù hợp nhất của từ mục tiêu dựa trên ngữ cảnh đầu vào và cơ sở tri thức từ vựng.

### Bước 3: Truy xuất ứng viên thay thế

Hệ thống lấy danh sách ứng viên thay thế từ file `taskB_ranking_all.jsonl`, được xây dựng từ gold seed và dữ liệu từ vựng đã xử lý.

### Bước 4: Xếp hạng bằng Task B

Task B reranker chấm điểm từng ứng viên theo mức độ phù hợp với câu đầu vào, nghĩa đã chọn và từ loại yêu cầu.

### Bước 5: Fallback bằng Gemini API nếu cần

Nếu nguồn ứng viên chính chưa đủ hoặc kết quả chưa phù hợp, hệ thống có thể gọi Gemini API để bổ sung ứng viên. Các ứng viên này vẫn được đưa qua Task B để rerank lại trước khi hiển thị.

### Bước 6: Hiển thị kết quả

Frontend hiển thị Top-k ứng viên thay thế phù hợp nhất, kèm điểm phù hợp và nút thay ứng viên vào câu gốc.

## 🚀 Hướng dẫn Cài đặt & Chạy ứng dụng

### 1. Tải model và dữ liệu runtime

Do thư mục model và dữ liệu runtime có dung lượng lớn, project không lưu trực tiếp thư mục `models/` và một số file trong `data/` trên GitHub.

Người dùng cần tải model và dữ liệu đã được build sẵn tại Google Drive:

[Link Google Drive ChromaDB](https://drive.google.com/drive/folders/1GsajtZa5J-4I57C50tBbcRCuvWDaYbS6?usp=sharing)

Sau khi tải về, giải nén và đặt các thư mục vào thư mục gốc của project:

```text
Vocab-Suggester/
├── app.py
├── requirements.txt
├── templates/
├── static/
├── data/
│   ├── final/
│   │   └── kb_gold_uid.jsonl
│   └── taskB/
│       └── taskB_ranking_all.jsonl
├── models/
│   ├── taskA_vietnamese_reranker/
│   └── taskB_vietnamese_reranker/
└── ...
```

Lưu ý: thư mục model cần có file trọng số như `model.safetensors` hoặc `pytorch_model.bin`.

### 2. Cài đặt thư viện

```bash
pip install -r requirements.txt
```

### 3. Cấu hình biến môi trường

Tạo file `.env` ở thư mục gốc và thêm cấu hình:

```env
KB_FILE=data/final/kb_gold_uid.jsonl
TASKB_CANDIDATE_FILE=data/taskB/taskB_ranking_all.jsonl

TASK_A_MODEL_PATH=models/taskA_vietnamese_reranker
TASK_B_MODEL_PATH=models/taskB_vietnamese_reranker

ENABLE_LLM_API_FALLBACK=1
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_CANDIDATE_MODEL=gemini-2.0-flash

FLASK_SECRET_KEY=change-this-secret-key
```

Nếu không muốn sử dụng Gemini fallback:

```env
ENABLE_LLM_API_FALLBACK=0
```

### 4. Khởi chạy ứng dụng

```bash
python app.py
```

Truy cập `http://localhost:5000` trên trình duyệt để sử dụng hệ thống.

## 📚 Nguồn dữ liệu

Dự án sử dụng các nguồn dữ liệu tiếng Việt gồm:

* underthesea words
* Hoàng Phê
* VN WordNet
* ViData / ViCon / ViSim

Các dữ liệu nguồn không được lưu trực tiếp trên GitHub do dung lượng và điều kiện sử dụng. Nếu muốn build lại toàn bộ pipeline từ đầu, cần chuẩn bị dữ liệu nguồn theo cấu trúc:

```text
data/
├── ViData/
├── vi-wordnet/
├── word-hoangphe.txt
└── words.txt
```

Sau đó chạy các script xử lý dữ liệu trong project để parse, merge, clean, build dataset và train lại mô hình.