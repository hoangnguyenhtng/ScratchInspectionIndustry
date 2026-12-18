# Chương trình thực hành bằng Scratch Inspection Lab

Mỗi bài nên lưu cấu hình, bảng kết quả và một tập ảnh sai để giải thích bằng chứng. Khi chuyển từ demo sang ảnh thật, thiết lập lại tiêu chuẩn QA, hiệu chuẩn và chia dữ liệu trước.

| Bài | Câu hỏi nghiên cứu | Thao tác | Sản phẩm bàn giao |
|---|---|---|---|
| 1. Thu ảnh | Xước nhỏ nhất còn bao nhiêu pixel? | Nhập FOV, pixel, tốc độ; so sánh trước/sau resize | `acquisition.json` và nhận xét giới hạn |
| 2. Quan sát | Xước sáng/tối khác nhau thế nào? | Chọn ảnh, đổi polarity và kernel; xem score/mask | Ảnh kết quả và giải thích từng bước |
| 3. Nhãn | Người gán nhãn có thống nhất không? | Vẽ mask, so sánh với nhãn cũ và quy định QA | Bộ hướng dẫn nhãn và các ca khó |
| 4. Baseline | Morphology đạt mức nào? | Chốt split, quét ngưỡng val, chạy test một lần | CSV val, cấu hình, JSON/CSV test |
| 5. Anomaly | Học ảnh tốt có lợi gì? | Train tham chiếu từ train/OK, chọn ngưỡng val | NPZ, tập báo nhầm và bỏ sót |
| 6. Segmentation | U-Net cải thiện nhóm lỗi nào? | Train U-Net, xem loss, chọn ngưỡng val, chạy test | Checkpoint, đường loss, đánh giá toàn ảnh |
| 7. Đo | Số đo từ mask có đáng tin không? | Nhập mm/pixel, đối chiếu mẫu chuẩn và vết thật | Bảng sai lệch dài/rộng và điều kiện hiệu chuẩn |
| 8. Nhiều hướng | Góc chiếu nào giúp quan sát? | Chụp cùng vật ở các hướng, thử riêng và fusion max | Bộ ảnh cùng sản phẩm, kết quả theo hướng |
| 9. Độ bền | Đổi ca hoặc lô có làm giảm chất lượng? | Thu tập mới theo thời gian/lô, giữ recipe cũ | Báo cáo theo nhóm dữ liệu và nguồn lỗi |
| 10. Hiệu năng | Thời gian nằm ở công đoạn nào? | Đo ảnh gốc, ROI, số hướng; xem score/postprocess/decode | P50/P95 và ngân sách toàn trạm dự kiến |

## Bài đầu tiên: khoảng 30 phút

1. Chạy ứng dụng, giữ thuật toán mặc định.
2. Mở một ảnh test/NG tại **Thử nghiệm trên ảnh**. Xem đường tâm, diện tích, số đo và quyết định.
3. Tăng ngưỡng đến khi một phần xước biến mất; giải thích vì sao chiều dài đo cũng thay đổi.
4. Giới hạn ROI cắt qua vết; xác nhận hệ thống chuyển sang REVIEW.
5. Tắt ROI, vào **Đánh giá & tối ưu**, quét ngưỡng trên val.
6. Chọn một ngưỡng dựa trên bỏ sót và loại nhầm. Tải cấu hình.
7. Giữ cấu hình, đánh giá test; lưu JSON và CSV.
8. Ghi rõ đây là dữ liệu tổng hợp và chưa có kết luận về sản phẩm thật.

## Khung so sánh thuật toán

| Phương pháp | Bộ dữ liệu/split | Ngưỡng | Recall NG tự động | Bỏ sót | Loại nhầm | REVIEW | IoU | P95 pipeline |
|---|---|---|---|---|---|---|---|---|
| Morphology | | | | | | | | |
| Tham chiếu | | | | | | | | |
| Tiny U-Net | | | | | | | | |

Giữ cùng tiêu chuẩn QA và tập kiểm tra. Ngưỡng từng thuật toán được chọn riêng trên val. Khi so sánh, nêu rõ số ảnh lỗi, số ảnh tốt, số mask và mức REVIEW; không kết luận chỉ từ accuracy hoặc một chỉ số tổng.

## Thu dữ liệu thật

Lưu ảnh gốc cùng product ID, lô, thời điểm, camera, exposure và hướng chiếu nếu có. Thu đủ biến thiên được chấp nhận của bề mặt và các ca dễ nhầm. Mẫu xước cần bao gồm gần giới hạn kích thước, độ tương phản thấp, các hướng khác nhau và các vùng quan sát khó.

Đặt group theo đơn vị phụ thuộc dữ liệu. Nếu nhiều ảnh chụp một sản phẩm hoặc nhiều crop cùng ảnh, giữ chúng trong một tập. Muốn đo khả năng chạy trên lô mới thì giữ lô mới làm test, thay vì chỉ chia ảnh ngẫu nhiên.

Ứng dụng nhập manifest chung; dữ liệu công khai như MVTec/Kolektor cần chuyển nhãn và đường dẫn về định dạng này. Không có bước tự tải hay tự đổi cách chia của các benchmark.
