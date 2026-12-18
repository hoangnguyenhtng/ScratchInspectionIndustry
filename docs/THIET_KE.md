# Thiết kế Scratch Inspection Lab

## Mục tiêu

Tạo một công cụ nghiên cứu cho người mới, có thể đi hết chuỗi từ yêu cầu QA đến kết quả kiểm tra trên ảnh. Cùng một lõi xử lý được dùng bởi giao diện và CLI để tránh khác biệt thuật toán giữa thử tay và đánh giá hàng loạt.

Đầu vào là ảnh tĩnh, các ảnh nhiều hướng đã căn chỉnh hoặc bộ dữ liệu có manifest. Đầu ra gồm vùng nghi ngờ, số đo 2D, quyết định QA và báo cáo có cấu hình để tái lập.

## Ánh xạ bài toán sang phần mềm

| Bài toán | Chức năng đã có | Phần cần mở rộng theo sản phẩm |
|---|---|---|
| Định nghĩa chất lượng | ROI, ngưỡng dài/rộng, nhãn QA | Nhiều vùng QA, mức độ nghiêm trọng, tiêu chuẩn riêng |
| Thiết kế thu ảnh | Tính lấy mẫu, nhòe, ảnh hưởng resize, bảng thử ánh sáng | Thử nghiệm quang học thật, camera/đèn/trigger |
| Quản lý dữ liệu | Manifest, group/split, kiểm tra ảnh/mask và trùng chính xác | Kho ảnh lớn, tìm ảnh gần trùng, phân quyền |
| Gán nhãn | Vẽ/tẩy mask, hoàn tác, nhãn QA, lưu phiên bản | Nhãn nhiều lớp, nhiều người duyệt, bất đồng QA |
| Định vị sản phẩm | ROI tĩnh và kiểm tra tọa độ | Tự căn chỉnh, định vị chi tiết, trải phẳng mặt cong |
| Phát hiện và phân vùng | Morphology, tham chiếu thống kê, Tiny U-Net | YOLO, PatchCore, EfficientAD theo thí nghiệm |
| Nhiều hướng chiếu | Kết hợp max của bản đồ điểm đã căn chỉnh | Căn chỉnh đa ảnh, mô hình riêng theo hướng, fusion học được |
| Đo lường | Đường tâm, diện tích, bề rộng xấp xỉ, mm/pixel | Bù méo, bất định phép đo, độ sâu và metrology 3D |
| Đánh giá | Ma trận 2×3 với REVIEW, IoU/Dice, timing | Đánh giá theo lô/thời gian, cỡ mẫu và khoảng tin cậy |
| Tối ưu | Quét ngưỡng trên val, giữ độ phân giải, suy luận U-Net theo mảnh | Chọn kiến trúc, FP16/INT8, GPU, bộ nhớ, pipeline sản xuất |
| Truy vết | JSON, CSV, ảnh, mask, model hash, cấu hình | CSDL lịch sử, camera ID, mã sản phẩm, phiên bản recipe |

## Kiến trúc

```mermaid
flowchart TD
    UI[Streamlit app.py] --> CORE[Lõi scratchlab]
    CLI[CLI tái lập thí nghiệm] --> CORE
    MANIFEST[Ảnh + mask + manifest.csv] --> DATA[Kiểm tra dữ liệu]
    DATA --> TRAIN[Huấn luyện từ train; chọn checkpoint trên val]
    TRAIN --> MODEL[NPZ hoặc checkpoint U-Net]
    MODEL --> CORE
    CORE --> SCORE[Bản đồ điểm H × W]
    SCORE --> ROI[ROI + ngưỡng + lọc diện tích]
    ROI --> GEO[Đường tâm + số đo 2D]
    GEO --> QA[OK / NG / REVIEW]
    QA --> REPORT[Báo cáo và ảnh kết quả]
    CORE --> EVAL[Đánh giá val/test và quét ngưỡng val]
```

### Module

| Module | Trách nhiệm |
|---|---|
| `imaging.py` | Đọc ảnh Unicode trên Windows, chuẩn hóa kiểu dữ liệu, thông số chất lượng và tính thu ảnh |
| `dataset.py` | Manifest, kiểm tra nhãn/group, mask, dữ liệu demo, lưu annotation |
| `detectors.py` | Giao diện Detector, morphology, mô hình tham chiếu và mô tả mô hình |
| `deep.py` | Tiny U-Net, tạo patch, loss, huấn luyện, checkpoint, suy luận theo mảnh |
| `pipeline.py` | Ngưỡng, ROI, connected components, skeleton, số đo, quy tắc QA |
| `evaluation.py` | Chỉ số ảnh/pixel, REVIEW riêng, thời gian, quét ngưỡng val |
| `reporting.py` | ZIP, JSON, CSV, PNG và score float32 |
| `annotation.py`, `mask_editor/` | Giao tiếp Python–canvas để vẽ mask, không dùng CDN |
| `cli.py` | Các tác vụ có thể chạy bằng lệnh |
| `app.py` | Luồng giao diện và điều phối phiên làm việc |

## Hợp đồng thuật toán

Một detector có `name` và phương thức:

```python
score(image: np.ndarray) -> np.ndarray
```

Ảnh đầu vào là grayscale uint8. Đầu ra phải cùng H×W, hữu hạn, trong [0, 1]. Điểm lớn nghĩa là vùng đáng nghi hơn; đây không phải cam kết xác suất. Lõi pipeline kiểm tra hợp đồng này trước khi đưa ra quyết định.

Có thể tích hợp PatchCore hoặc EfficientAD bằng adapter: xử lý ảnh theo preprocessing của phương pháp, chạy mô hình, trả bản đồ điểm về đúng tọa độ ảnh. Cần công bố cách đưa anomaly score về [0,1] và cố định phép chuyển đổi sau val. Không chuẩn hóa min/max riêng từng ảnh vì sẽ làm ý nghĩa ngưỡng thay đổi.

Mô hình classification thuần ảnh không trả được bản đồ pixel, nên cần một hợp đồng riêng nếu bổ sung. Bounding box trong bản hiện tại được suy ra từ vùng segmentation; chưa có detector YOLO riêng.

## Ba thuật toán đang triển khai

### Morphology đa kích thước

Tính top-hat cho cấu trúc sáng và black-hat cho cấu trúc tối với các kernel ellipse được chọn. Kết hợp bằng max, chia 255 để giữ thang cố định. Không resize toàn ảnh và không áp dụng opening xóa xước mảnh mặc định.

Ưu điểm: dễ giải thích, không cần ảnh huấn luyện. Nhược điểm: texture hợp lệ cũng có thể phản hồi mạnh; kernel cần phù hợp tỷ lệ vết xước.

### Tham chiếu ảnh tốt

Trên ảnh đã căn chỉnh, trích bốn kênh: cường độ làm trơn, gradient x, gradient y và sai khác với nền cục bộ. Tích lũy trung bình/phương sai bằng Welford để không giữ toàn bộ ảnh train trong bộ nhớ.

Suy luận lấy z-score lớn nhất qua các kênh, chuyển bằng `1 - exp(-z/6)`. Có sàn độ lệch chuẩn để tránh khuếch đại nhiễu nhỏ. Các hằng số thuộc phiên bản mô hình hiện tại; cần được thí nghiệm trên dữ liệu thật.

Đây là baseline thống kê theo vị trí. Chuyển dịch sản phẩm hoặc đổi điều kiện chiếu có thể gây báo nhầm. Không dùng chung một mô hình tham chiếu cho nhiều hướng sáng trong chức năng fusion hiện tại.

### Tiny U-Net

U-Net 3 mức giảm mẫu, kênh nền 8. Tiền xử lý grayscale bằng `(gray - GaussianBlur(gray, sigma=3)) / 64`, giới hạn [-3,3], tăng tương phản cục bộ mà không kéo min/max từng ảnh. Phép biến đổi được lưu trong checkpoint và áp dụng giống nhau khi suy luận. Huấn luyện CPU bằng Adam, learning rate 0.001, batch 8, patch 128, BCE có trọng số foreground 10 cộng Dice gộp trên batch. Batch có target rỗng chỉ dùng BCE để không tạo một hạng Dice bị chi phối bởi ảnh không có foreground. Mỗi ảnh train tạo hai crop, trong đó một crop của ảnh có mask được chọn theo foreground; có lật ngang đồng bộ ảnh/mask.

Checkpoint có val loss thấp nhất trên crop cố định được lưu, không dùng test. Loss val dùng để chọn checkpoint, không thay cho đánh giá pixel toàn ảnh. Suy luận mảnh 256, overlap 32, trọng số Hann có sàn dương để tránh chia 0 ở biên. Có padding phản chiếu 32 px bên ngoài ảnh để giảm ảnh hưởng zero-padding của mạng lên biên ảnh thật. Không giảm kích thước ảnh gốc.

Checkpoint chứa kiến trúc, seed, lịch sử loss, epoch tốt nhất và group train/val. Bản này không tải trọng số tiền huấn luyện và chưa triển khai distillation hoặc lượng tử hóa.

## Quy tắc quyết định

1. Bản đồ điểm được threshold; closing 3×3 chỉ dùng khi bật.
2. Giữ vùng liên thông có diện tích từ `min_area_px`.
3. Mỗi vùng được đo đường tâm, diện tích, bề rộng trung bình xấp xỉ.
4. Vùng vượt đồng thời ngưỡng dài và rộng có `reject=true`.
5. Nếu vùng được giữ chạm biên ROI/ảnh hoặc độ nét thấp hơn ngưỡng đã bật: `REVIEW`.
6. Nếu không cần REVIEW và có vùng reject: `NG`; các trường hợp còn lại: `OK`.

REVIEW được ưu tiên để tránh xem phép quan sát bị cắt/mất nét như một quyết định hoàn chỉnh. Trường `reject_regions` vẫn giúp người kiểm tra thấy các vùng vượt chuẩn. Ảnh không đọc được hoặc cấu hình sai trả lỗi, không trả OK.

`min_area_px` là lọc ứng viên, không phải tiêu chuẩn vật lý hoàn chỉnh. Chiều dài đường tâm là tổng các đoạn gồm nhánh, không phải chiều dài đường đi dài nhất. Bề rộng `area/length` chỉ xấp xỉ, tối thiểu 1 px. Sau hiệu chuẩn, độ dài nhân mm/pixel và diện tích nhân bình phương tỷ lệ.

## Dữ liệu và kiểm chứng

`group` phải được chọn theo nguồn gây phụ thuộc dữ liệu thực tế. Giữ chung sản phẩm là yêu cầu tối thiểu; có thể cần chia theo lô/ngày/camera nếu muốn đo khả năng tổng quát hóa tương ứng.

Audit phát hiện group ở nhiều tập, đường dẫn không hợp lệ, ảnh trùng chính xác sau giải mã, mask lệch kích thước và ảnh NG có mask rỗng. Audit chưa phát hiện ảnh gần trùng, nguồn gốc các ảnh crop bị đặt group sai hoặc lỗi gán nhãn ngoại quan.

Nhãn QA toàn ảnh và mask vùng xước được tách nghĩa: một ảnh OK có thể có mask dấu vết dưới chuẩn. Nếu ảnh OK không có mask, hệ thống giả định mask rỗng. Đổi ROI hoặc tiêu chuẩn QA cần rà soát nhãn toàn ảnh trước khi so sánh.

Chọn ngưỡng bằng val; hàm sweep từ chối `split=test`. Giao diện vẫn cho xem từng ảnh test để học; quy trình nghiên cứu chính thức cần hạn chế việc chỉnh mô hình sau khi đã xem test và thu một tập test mới khi cần.

## Truy vết và đầu ra

ZIP của một lần kiểm tra gồm `report.json`, `overlay.png`, `mask.png`, `score.png`, `score.npy`, `regions.csv`. `score.npy` giữ float32 để thí nghiệm tiếp; PNG chỉ phục vụ xem. JSON chứa cấu hình, thuật toán, mô tả detector/model hash, image hash, số đo, lý do REVIEW và timing.

Đánh giá hàng loạt ghi cấu hình cùng model hash và kết quả từng ảnh. Các phép đo thời gian là offline: timing pipeline chưa bao gồm hashing metadata, đọc mask đánh giá, truyền file, camera hoặc PLC. Giao diện hiển thị p95 của các mẫu chạy trong phiên, chưa có warm-up hoặc thống kê năng suất hệ thống sản xuất.

## Đường mở rộng sang nhà máy

Luồng tích hợp đề xuất: trigger → camera adapter → product ID + ảnh → alignment → detector → QA → result sink/PLC → lưu kết quả. Mỗi product ID phải có đủ ảnh/hướng cần thiết trước khi quyết định. Thiếu ảnh, lỗi camera hoặc quá hạn cần một trạng thái lỗi/kiểm tra lại được thống nhất với hệ thống điều khiển.

Các điểm tích hợp nên tách riêng:

- `ImageSource`: SDK camera/line-scan, trigger, timestamp, exposure và camera ID.
- `Aligner`: tìm vật và đưa ROI về hệ tọa độ chuẩn; đo sai số căn chỉnh.
- `Recipe`: tiêu chuẩn từng mã sản phẩm, cấu hình camera/đèn, mô hình và ngưỡng đã phê duyệt.
- `ResultSink`: PLC, cơ cấu phân loại, cơ sở dữ liệu và lưu ảnh.
- `Monitor`: phân bố độ sáng/độ nét, tỷ lệ REVIEW, loại nhầm theo QA đối chứng và sự thay đổi giữa các ca.

Trước khi dùng để quyết định sản phẩm thật, cần dữ liệu đại diện từ trạm, tiêu chuẩn QA thống nhất, đối chứng phép đo, đánh giá theo nhóm lỗi và kiểm tra thời gian toàn hệ thống. Những phần này phụ thuộc sản phẩm và phần cứng nên không được suy ra từ demo.

## Tài liệu kỹ thuật đối chiếu

- [OpenCV morphology](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html).
- [Streamlit](https://docs.streamlit.io/).
- [U-Net](https://arxiv.org/abs/1505.04597).
- [PatchCore — hướng mở rộng](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf).
- [EfficientAD — hướng mở rộng](https://openaccess.thecvf.com/content/WACV2024/papers/Batzner_EfficientAD_Accurate_Visual_Anomaly_Detection_at_Millisecond-Level_Latencies_WACV_2024_paper.pdf).
