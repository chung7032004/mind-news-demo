# MIND-small News Recommendation Demo

Web demo tiếng Việt cho các checkpoint MIND-small có sẵn. Ứng dụng không huấn luyện lại: `Engine` khởi tạo các hàm mô hình và chấm điểm từ notebook, nạp checkpoint hiện có, còn web đọc ranking dev đã xuất trước để phản hồi nhanh.

## Chạy trên Windows

Mở PowerShell tại thư mục dự án. Sao chép `.env.example` thành `.env` và sửa đường dẫn nếu dữ liệu, notebook hoặc run output nằm ở vị trí khác:

```powershell
Copy-Item .env.example .env
```

Các biến:

- `MIND_DATA_ROOT`: thư mục chứa `MINDsmall_train` và `MINDsmall_dev` (hoặc thư mục dự án nếu các thư mục này nằm ngay bên trong).
- `MIND_OUT`: thư mục run có `config.json`, checkpoint `*_seed{SEED}.pt`, `articles.csv` và đặc trưng đã xuất.
- `MIND_NOTEBOOK`: đường dẫn notebook dùng để tái sử dụng `load_ranker` và `score_impression`.
- `MIND_DEVICE`: `cpu` mặc định; đặt `cuda` nếu PyTorch/CUDA của máy tương thích.

Ví dụ đường dẫn tuyệt đối trong `.env`:

```dotenv
MIND_DATA_ROOT=E:\du-an\MIND\data
MIND_OUT=E:\du-an\MIND\results\mind_tgat_v2_full\RUN_ID
MIND_NOTEBOOK=E:\du-an\MIND\notebook2559423379.ipynb
MIND_DEVICE=cpu
```

## 1. Kiểm tra Engine và checkpoint

Trong môi trường Python có các dependency trong `demo/requirements.txt`:

```powershell
python demo\export_demo_rankings.py --check
```

Engine đọc train/dev, config và feature artifact hiện có; checkpoint thiếu sẽ không được công bố. Lỗi checkpoint hỏng hoặc không tương thích được báo rõ. Không có bước train.

## 2. Chấm sẵn impression dev

Chọn mẫu cố định 1.000 impression (seed 42) cho các mô hình có checkpoint và hai baseline:

```powershell
python demo\export_demo_rankings.py --limit 1000 --seed 42
```

Script ghi `demo_impressions.csv`, `demo_rankings.csv`, `demo_history.csv` và `demo_manifest.json` vào `MIND_OUT`. Dùng `--limit 8` để kiểm tra nhanh. Có thể chạy lại với seed khác để tạo mẫu khác.

## 3. Mở web

```powershell
python demo\run_demo.py --out-dir "results\mind_tgat_v2_full\<RUN_ID>"
```

Mở <http://127.0.0.1:8019>. Nếu cổng đang được dùng, chọn cổng khác bằng `--port`. Lần đầu `run_demo.py` tạo `.venv` và cài dependency trong `demo/requirements.txt`; có thể chạy lệnh `uvicorn` trực tiếp từ môi trường Python đã cài đủ thư viện để dùng môi trường hiện tại.

```powershell
python -m uvicorn server.main:app --app-dir demo --host 127.0.0.1 --port 8019
```

## Tính năng và phạm vi

- **Lướt tin:** lọc theo từ khóa/thể loại, chọn người dùng từ dev, xem/xóa bài đã đọc trong phiên.
- **Gợi ý & phân tích:** top 10, điểm, thứ hạng, bài click thật, lý do nội dung gần nhất; so sánh tối đa ba mô hình. Khi thêm/xóa lịch sử phiên, Engine chấm lại các candidate impression đó.
- **Phân tích:** AUC, MRR, nDCG@5, nDCG@10 và Recall@10 đọc trực tiếp từ `metrics_by_seed.csv`; các biểu đồ Hit@K, thứ hạng click, thể loại, Jaccard top 10 và cold-start/History dài dùng mẫu ranking đã xuất.
- **Về mô hình:** mô tả và siêu tham số từ `config.json`.
- **Nhân quả thời gian:** graph của notebook chỉ lấy cạnh có timestamp nhỏ hơn thời điểm impression. Lượt đọc giả lập chỉ cập nhật hồ sơ nội dung, không chèn cạnh giả vào graph.
- **Cold-start ID:** LightGCN, TCCM-MIND, NPA và LSTUR bị chặn cho user không xuất hiện trong tập fit; giao diện báo rõ thay vì tạo dự đoán cho ID không được học.
- Nút CSV tải toàn bộ ranking của mẫu đã chấm sẵn.

Đây là demo nghiên cứu trên log MIND-small năm 2019, không phải dịch vụ tin tức trực tiếp, A/B test hoặc dự báo CTR thực tế.

## Kiểm thử

```powershell
python -m unittest discover -s demo\tests -v
```
