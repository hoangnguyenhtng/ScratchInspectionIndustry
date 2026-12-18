# Kết quả chạy thử trên dữ liệu tổng hợp

Bộ dữ liệu có 66 ảnh 256×384: train 24 OK + 12 NG, val 8 OK + 6 NG, test 10 OK + 6 NG. Mỗi ảnh là một sản phẩm/group độc lập trong bộ sinh mẫu. Dữ liệu mô phỏng nền kim loại, nhiễu nhẹ, chấm nhỏ được chấp nhận và xước sáng/tối.

Đây là kiểm chứng phần mềm và ví dụ so sánh; chưa phải đánh giá trên sản phẩm thật. Demo có cấu trúc đơn giản thuận lợi cho morphology, không dùng bảng này để xếp hạng thuật toán tổng quát.

| Phương pháp | Ngưỡng | TP / FN | TN / FP | REVIEW | IoU pixel gộp | Dice pixel gộp |
|---|---:|---:|---:|---:|---:|---:|
| Morphology đa kích thước | 0.12 | 6 / 0 | 10 / 0 | 0 | 0.9944 | 0.9972 |
| Tham chiếu 24 ảnh train/OK | 0.55 | 6 / 0 | 10 / 0 | 0 | 0.2701 | 0.4253 |
| Tiny U-Net, 6 epoch | 0.08 | 6 / 0 | 10 / 0 | 0 | 0.2099 | 0.3470 |

U-Net được chọn checkpoint bằng loss val, sau đó quét ngưỡng trên val; ngưỡng 0.08 được chốt trước khi chạy test. Các ngưỡng demo của hai baseline là cấu hình minh họa được cung cấp sẵn, chưa phải quy trình tối ưu thống kê độc lập cho bài toán thật.

Cả ba trả đúng nhãn sản phẩm trên 16 ảnh test, nhưng vùng phân đoạn của mô hình tham chiếu và U-Net còn rộng hoặc không khớp tốt. Vì vậy, kết quả phân loại đúng chưa chứng minh rằng các số đo từ mask đủ chính xác để làm tiêu chuẩn QA. U-Net nhỏ mới huấn luyện 6 epoch cũng chưa phải mô hình được tối ưu.

Các báo cáo máy đọc được đi kèm repository:

- `examples/demo_reports/demo_classical_test/metrics.json` và `predictions.csv`.
- `examples/demo_reports/demo_reference_test/metrics.json` và `predictions.csv`.
- `examples/demo_reports/demo_unet_val/thresholds.csv`.
- `examples/demo_reports/demo_unet_test/metrics.json` và `predictions.csv`.
- Mô hình ở `examples/demo_models/demo_reference.npz`, `examples/demo_models/demo_unet.pt`.

Thời gian trong JSON được đo offline trên CPU của máy chạy thử. Nó thay đổi theo tải máy và chưa bao gồm camera/giao diện/PLC; không phải cam kết thời gian chu kỳ sản xuất.

## Kiểm chứng giao diện

Kiểm tra tự động Streamlit bao phủ các trang, huấn luyện tham chiếu, kiểm tra một ảnh, đánh giá và quét ngưỡng. Kiểm tra Chrome headless xác nhận:

- Mở giao diện từ server local.
- Vẽ mask bằng chuột, gửi về Python và tải đúng PNG có foreground.
- Kiểm tra ảnh lỗi và tải ZIP báo cáo.
- Không ghi nhận lỗi JavaScript trong các thao tác trên.

Ảnh chụp đi kèm ở `docs/images/`. Khi chạy lại, ảnh chụp và tệp tải thử mới được ghi ở `artifacts/browser/`. Script tái lập: `scripts/browser_smoke.py`, cần server ở cổng 8501 và Playwright; không phải phụ thuộc chạy ứng dụng thông thường.
