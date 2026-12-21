# Scratch Inspection Lab

Ứng dụng tiếng Việt để học, thử nghiệm và đánh giá kiểm tra vết xước. Có giao diện Streamlit, thư viện xử lý độc lập và CLI để tái lập thí nghiệm.

![Giao diện Scratch Inspection Lab](docs/images/overview.png)

## Lấy dự án về máy ở nhà

Cài Git và Python 3.11 trở lên, rồi chạy trong PowerShell:

```powershell
git clone https://github.com/hoangnguyenhtng/ScratchInspectionIndustry.git
cd ScratchInspectionIndustry
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Mở <http://localhost:8501>. Dữ liệu demo được tạo tự động khi chạy lần đầu. Các mô hình mẫu trong `examples/demo_models/` có sẵn ngay sau khi clone. Trên Linux/macOS, dùng `.venv/bin/python` thay cho `.\.venv\Scripts\python.exe`.

Nếu dùng lại bản đã clone, lấy thay đổi mới bằng `git pull --ff-only`.

## Chạy nhanh

Yêu cầu Python 3.11 trở lên. Trong thư mục dự án:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Mở <http://localhost:8501>. Có thể dùng `./run.ps1`; script ưu tiên Python trong `.venv` nếu có. Ứng dụng tự tạo 66 ảnh tổng hợp ở `data/demo` khi chạy lần đầu, không cần tải ảnh hoặc trọng số từ Internet.

Để tạo môi trường riêng:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Để dùng U-Net, cài thêm PyTorch vào đúng môi trường đang chạy ứng dụng:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[deep,test]"
```

Nếu không dùng `.venv`, thay đường dẫn Python trong lệnh bằng `python`. Xử lý ảnh truyền thống và tham chiếu ảnh tốt hoạt động khi chưa cài PyTorch.

## Có thể thực hiện

- Tính mm/pixel, số pixel trên bề rộng xước, giới hạn phơi sáng do chuyển động và ảnh hưởng của resize.
- Đọc bộ ảnh có manifest, kiểm tra ảnh/mask, group trùng giữa các tập và ảnh trùng nội dung chính xác.
- Vẽ/tẩy mask bằng chuột, hoàn tác, tải PNG hoặc lưu vào bộ dữ liệu. Khi lưu, chương trình giữ bản manifest cũ và phiên bản mask cũ.
- Phát hiện bằng top-hat/black-hat đa kích thước, lựa chọn xước sáng/tối.
- Học mô hình thống kê từ ảnh train/OK đã căn chỉnh; lưu/nạp `.npz`.
- Huấn luyện Tiny U-Net cục bộ bằng BCE + Dice, chọn checkpoint trên val; lưu/nạp `.pt` với `weights_only=True`.
- Suy luận U-Net theo mảnh 256 px, chồng lấn 32 px và ghép có trọng số, giữ kích thước ảnh gốc.
- Kết hợp điểm của 2–8 ảnh đã căn chỉnh từ nhiều hướng chiếu bằng phép max, với morphology hoặc U-Net.
- Giới hạn ROI; phân tích vùng, đường tâm, bề rộng xấp xỉ và kích thước vật lý sau hiệu chuẩn.
- Trả `OK`, `NG` hoặc `REVIEW`, xuất ảnh phủ vùng, mask, điểm float32, CSV và báo cáo JSON.
- Đánh giá từng ảnh, IoU/Dice, tỷ lệ bỏ sót/loại nhầm/kiểm tra lại và độ trễ offline.
- Quét ngưỡng chỉ trên val; giữ test cho đánh giá cuối.

## Dùng dữ liệu của bạn

Chọn **Thư mục của tôi** ở thanh bên, nhập thư mục có `manifest.csv`:

```text
my_dataset/
  manifest.csv
  images/
    a.png
    b.png
    c.png
  masks/
    a.png
    c.png
```

```csv
image,mask,label,group,split
images/a.png,masks/a.png,1,product_001,train
images/b.png,,0,product_002,val
images/c.png,masks/c.png,1,product_003,test
```

- `image`, `mask`: đường dẫn tương đối trong bộ dữ liệu; `mask` có thể bỏ trống.
- `label`: nhãn QA toàn sản phẩm, `0` = OK, `1` = NG.
- `group`: đơn vị phải giữ chung một tập, ví dụ sản phẩm, chuỗi chụp hoặc lô.
- `split`: `train`, `val`, `test`.
- Mask: nền bằng 0, vùng xước > 0, cùng kích thước ảnh. Hỗ trợ cả mask 0/1 và 0/255.
- Ảnh OK không có mask được xem là mask rỗng. Nếu có dấu vết được chấp nhận theo QA, hãy cung cấp mask tương ứng.
- Huấn luyện U-Net cần mask cho mọi ảnh NG của train/val; ảnh OK có thể dùng mask rỗng ngầm định.
- Nhãn QA phải đúng với ROI và tiêu chuẩn dài/rộng đang áp dụng. Đổi tiêu chuẩn có thể đòi hỏi đánh giá lại nhãn.

Bộ ví dụ nhỏ ở trên minh họa định dạng; huấn luyện/đánh giá thực tế cần nhiều mẫu hơn và có cả hai nhãn ở val/test.

## Quy trình thực hành đầu tiên

1. Mở **Thử nghiệm trên ảnh**, chọn một ảnh test/NG và thay ngưỡng/kernel.
2. Vào **Đánh giá & tối ưu**, quét ngưỡng trên val, tải bảng kết quả và cấu hình.
3. Giữ cấu hình, chọn test và chạy đánh giá cuối.
4. Vào **Dữ liệu & huấn luyện**, học tham chiếu ảnh tốt; chọn thuật toán đó ở thanh bên, lặp lại bước 2–3.
5. Nếu có PyTorch, huấn luyện U-Net, xem loss, chọn ngưỡng riêng trên val rồi đánh giá test.

Các chỉ số trên demo tổng hợp chỉ kiểm tra luồng phần mềm. Cần đo lại trên dữ liệu thật từ điều kiện sản xuất mục tiêu.

## CLI

Các lệnh sau không cần mở giao diện:

```powershell
python -m scratchlab.cli demo --output data/demo
python -m scratchlab.cli audit --dataset data/demo
python -m scratchlab.cli inspect data/demo/images/test/0061_NG.png --output artifacts/single
python -m scratchlab.cli evaluate --dataset data/demo --split test --output artifacts/classical_test
python -m scratchlab.cli sweep --dataset data/demo --output artifacts/classical_val
python -m scratchlab.cli train-reference --dataset data/demo --output artifacts/reference.npz
python -m scratchlab.cli evaluate --dataset data/demo --algorithm reference --model artifacts/reference.npz --config examples/reference_config.json --output artifacts/reference_test
python -m scratchlab.cli train-unet --dataset data/demo --epochs 6 --output artifacts/unet.pt
```

Đối với U-Net, dùng `sweep --algorithm unet --model artifacts/unet.pt` để xem các ngưỡng trên val. Sau khi chọn, lưu ngưỡng vào một JSON giống `examples/inspection_config.json`, rồi chạy `evaluate --algorithm unet --model ... --config ... --split test`.

Repository có sẵn các mô hình demo đã chạy ở `examples/demo_models/demo_reference.npz` và `examples/demo_models/demo_unet.pt`. Có thể chọn thuật toán rồi nạp tệp tương ứng ở thanh bên. U-Net demo được huấn luyện 6 epoch; ngưỡng 0.08 trong `examples/unet_demo_config.json` được chọn bằng val tổng hợp. Đây là cấu hình riêng của demo, cần chọn lại khi đổi dữ liệu hoặc trọng số. Thư mục `artifacts/` dành cho kết quả mới tạo trên từng máy.

```powershell
python -m scratchlab.cli evaluate --dataset data/demo --algorithm unet --model examples/demo_models/demo_unet.pt --config examples/unet_demo_config.json --split test --output artifacts/demo_unet_test
```

Các báo cáo mẫu được lưu trong `examples/demo_reports/`. Bộ ảnh ở `data/`, kết quả mới ở `artifacts/`, môi trường Python và cache được tạo cục bộ, không đưa vào Git.

## Quy ước đánh giá

- `auto_recall = NG thực tế được trả NG / tổng NG thực tế`.
- `miss_rate = NG thực tế được trả OK / tổng NG thực tế`.
- `false_reject_rate = OK thực tế được trả NG / tổng OK thực tế`.
- REVIEW báo riêng theo từng nhãn; không được tính thành phát hiện NG tự động. `auto_recall + miss_rate` có thể nhỏ hơn 1 vì còn REVIEW.
- IoU/Dice gộp đếm pixel foreground, không cộng true-negative nền. Khi tất cả mask đều rỗng, chỉ số gộp là `null` thay vì tạo điểm hoàn hảo.
- Ảnh NG thiếu mask vẫn được đánh giá nhãn toàn ảnh, không tham gia IoU/Dice. Báo cáo ghi số ảnh đã đánh giá mask.
- Khi có ROI, chỉ số pixel tính trong ROI; nhãn toàn ảnh vẫn là nhãn trong manifest.
- Thời gian đo là pipeline offline và giải mã ảnh, không gồm chụp camera, tải file qua web, giao diện, PLC hoặc năng suất chạy song song.

## Phạm vi hiện tại

Tham chiếu ảnh tốt là baseline Gaussian theo vị trí và đặc trưng cục bộ, **không phải PatchCore/PaDiM/EfficientAD**. Tiny U-Net là mô hình nhỏ huấn luyện từ đầu, chưa được kiểm chứng trên sản phẩm thật. Các điểm số giữa ba thuật toán không cùng ý nghĩa và cần ngưỡng riêng.

Chương trình chưa tự căn chỉnh ảnh, điều khiển camera công nghiệp, đo chiều sâu hoặc giao tiếp PLC. Chiều dài là tổng đường tâm gồm các nhánh; bề rộng trung bình xấp xỉ diện tích/chiều dài. Hiệu chuẩn hiện giả định mm/pixel đồng đều trên mặt phẳng, chưa bù méo quang học hoặc phối cảnh.

Ảnh uint16 được chia 257 về uint8, không tự kéo histogram theo từng ảnh. Dữ liệu camera 10/12-bit hoặc yêu cầu tương phản rất nhỏ cần quy đổi có hiệu chuẩn trước.

## Kiểm tra

```powershell
python -m pytest -q
```

Các kiểm tra bao gồm xước sáng/tối, dấu vết dưới ngưỡng QA, ROI và REVIEW, đơn vị đo, chống rò rỉ dữ liệu, semantics của mask, thống kê đánh giá, xuất báo cáo, huấn luyện/suy luận U-Net và luồng giao diện Streamlit. Kiểm tra U-Net được bỏ qua nếu chưa cài PyTorch.

Xem [thiết kế hệ thống](docs/THIET_KE.md), [các bài thực hành](docs/THUC_HANH.md) và [kết quả chạy demo](docs/KET_QUA_DEMO.md).
