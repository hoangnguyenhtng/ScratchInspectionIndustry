from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from scratchlab import __version__
from scratchlab.dataset import audit_dataset, create_demo, load_manifest, read_mask, save_annotation
from scratchlab.detectors import ClassicalDetector, NormalReferenceDetector, detector_description
from scratchlab.evaluation import evaluate, sweep_thresholds
from scratchlab.imaging import acquisition_plan, decode_image, png_bytes, quality_stats, read_image
from scratchlab.pipeline import InspectionConfig, inspect, inspect_from_score
from scratchlab.reporting import inspection_zip

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "data" / "demo"
ARTIFACTS = ROOT / "artifacts"

st.set_page_config(page_title="Scratch Inspection Lab", page_icon="🔬", layout="wide")
st.markdown("""
<style>
.block-container {padding-top:2rem;max-width:1440px}
.eyebrow {color:#0f766e;font-size:.8rem;font-weight:700;letter-spacing:.13em}
.intro {color:#526778;max-width:850px;line-height:1.65}
div[data-testid="stMetric"] {background:white;border:1px solid #dce5ed;border-radius:12px;padding:14px}
</style>
""", unsafe_allow_html=True)


def json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def percent(value) -> str:
    return "Chưa có mẫu" if value is None else f"{value:.1%}"


def dataset_root() -> Path:
    create_demo(DEMO)
    choice = st.sidebar.radio("Bộ dữ liệu", ["Demo tổng hợp", "Thư mục của tôi"], key="dataset_source")
    if choice == "Demo tổng hợp":
        return DEMO
    text = st.sidebar.text_input("Thư mục chứa manifest.csv", value=str(DEMO), key="dataset_path")
    return Path(text).expanduser().resolve()


def configure():
    st.sidebar.markdown("---")
    algorithm = st.sidebar.selectbox("Thuật toán", ["Xử lý ảnh truyền thống", "Tham chiếu ảnh tốt", "Tiny U-Net"], key="algorithm")
    default = {"Xử lý ảnh truyền thống": .12, "Tham chiếu ảnh tốt": .55, "Tiny U-Net": .5}[algorithm]
    threshold = st.sidebar.slider("Ngưỡng tách vùng", .01, 1.0, default, .01, key=f"threshold_{algorithm}",
                                  help="Điểm càng cao càng khác nền/giống vùng xước theo thuật toán. Điểm chưa được hiệu chuẩn thành xác suất.")
    with st.sidebar.expander("Lọc vùng và tiêu chuẩn QA"):
        area = st.number_input("Diện tích vùng nhỏ nhất (px²)", min_value=1, value=6, step=1, key="min_area")
        scale_enabled = st.checkbox("Đã hiệu chuẩn mm/pixel", key="calibration_enabled")
        scale = st.number_input("mm/pixel", min_value=.000001, value=.02, format="%.6f", key="scale") if scale_enabled else None
        unit = "mm" if scale else "px"
        length = st.number_input(f"Độ dài loại bỏ từ ({unit})", min_value=0., value=.3 if scale else 15., step=.1 if scale else 1., key=f"qa_length_{unit}")
        width = st.number_input(f"Bề rộng trung bình loại bỏ từ ({unit})", min_value=0., value=.02 if scale else 1., step=.01 if scale else 1., key=f"qa_width_{unit}")
        close = st.checkbox("Nối khe hở bằng closing 3 × 3", value=False, key="close_gaps")
        focus = st.number_input("Ngưỡng độ nét tối thiểu (0 = tắt)", min_value=0., value=0., key="focus_threshold",
                                help="Cần xác lập bằng ảnh tốt và ảnh mất nét trên chính trạm của bạn.")
        st.caption("Một vùng vượt cả ngưỡng dài và rộng sẽ bị đánh NG. Diện tích chỉ dùng lọc vùng nhỏ.")
    roi = None
    with st.sidebar.expander("Vùng kiểm tra ROI"):
        if st.checkbox("Giới hạn ROI hình chữ nhật", key="roi_enabled"):
            x = st.number_input("X", min_value=0, value=0, key="roi_x")
            y = st.number_input("Y", min_value=0, value=0, key="roi_y")
            w = st.number_input("Rộng (px)", min_value=1, value=384, key="roi_w")
            h = st.number_input("Cao (px)", min_value=1, value=256, key="roi_h")
            roi = (int(x), int(y), int(w), int(h))
    config = InspectionConfig(threshold=threshold, min_area_px=int(area),
                              reject_length_px=length / scale if scale else length,
                              reject_width_px=width / scale if scale else width,
                              mm_per_pixel=scale, roi=roi, close_gaps=close, min_focus_variance=focus)
    polarity = "both"
    sizes = (5, 11, 21)
    if algorithm == "Xử lý ảnh truyền thống":
        with st.sidebar.expander("Tham số xử lý ảnh"):
            mapping = {"Cả sáng và tối": "both", "Xước sáng": "bright", "Xước tối": "dark"}
            polarity = mapping[st.selectbox("Biểu hiện vết xước", list(mapping), key="polarity")]
            selected = st.multiselect("Kích thước kernel (px)", [3, 5, 7, 11, 15, 21, 31, 51], default=[5, 11, 21], key="kernels")
            sizes = tuple(selected)
    elif algorithm == "Tham chiếu ảnh tốt":
        uploaded = st.sidebar.file_uploader("Nạp mô hình tham chiếu .npz", type=["npz"], key="reference_upload")
        if uploaded:
            signature = hashlib.sha256(uploaded.getvalue()).hexdigest()
            if st.session_state.get("reference_upload_hash") != signature:
                st.session_state.reference = NormalReferenceDetector.from_bytes(uploaded.getvalue())
                st.session_state.reference_upload_hash = signature
    else:
        uploaded = st.sidebar.file_uploader("Nạp Tiny U-Net .pt", type=["pt"], key="unet_upload")
        if uploaded:
            signature = hashlib.sha256(uploaded.getvalue()).hexdigest()
            if st.session_state.get("unet_upload_hash") != signature:
                from scratchlab.deep import UNetDetector
                st.session_state.unet = UNetDetector.from_bytes(uploaded.getvalue())
                st.session_state.unet_bytes = uploaded.getvalue()
                st.session_state.unet_upload_hash = signature
    if algorithm == "Xử lý ảnh truyền thống":
        detector = ClassicalDetector(sizes, polarity)
    elif algorithm == "Tham chiếu ảnh tốt":
        detector = st.session_state.get("reference")
    else:
        detector = st.session_state.get("unet")
    return algorithm, detector, config


def overview(samples):
    st.markdown('<div class="eyebrow">VISION AI · RESEARCH WORKBENCH</div>', unsafe_allow_html=True)
    st.title("Từ ảnh bề mặt đến quyết định chất lượng")
    st.markdown('<p class="intro">Một phòng thí nghiệm nhỏ để quan sát vết xước, so sánh thuật toán và hiểu vì sao hệ thống bỏ sót hoặc loại nhầm. Bắt đầu bằng ảnh demo, sau đó đưa bộ ảnh của bạn vào cùng quy trình.</p>', unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.metric("Ảnh trong bộ dữ liệu", len(samples))
    b.metric("Ảnh dùng huấn luyện", sum(s.split == "train" for s in samples))
    c.metric("Ảnh chọn ngưỡng", sum(s.split == "val" for s in samples))
    d.metric("Ảnh kiểm tra cuối", sum(s.split == "test" for s in samples))
    st.info("Demo là dữ liệu tổng hợp để học và kiểm tra luồng phần mềm. Kết quả demo không đại diện cho độ chính xác trên dây chuyền.")
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Quy trình thực hành")
        st.markdown("""
1. **Thiết kế thu ảnh:** tính mm/pixel và giới hạn nhòe chuyển động.
2. **Dữ liệu & huấn luyện:** kiểm tra dữ liệu, học từ ảnh tốt hoặc ảnh có mask.
3. **Gán nhãn:** vẽ vùng xước và lưu nhãn QA.
4. **Thử nghiệm:** xem ảnh, bản đồ điểm, mask và số đo.
5. **Đánh giá & tối ưu:** chọn ngưỡng trên val rồi đánh giá test.
""")
    with right:
        st.subheader("Ba hướng để so sánh")
        st.markdown("""
**Xử lý ảnh truyền thống:** top-hat / black-hat đa kích thước. Chạy ngay, không cần huấn luyện.

**Tham chiếu ảnh tốt:** mô hình thống kê theo vị trí của ảnh đã căn chỉnh. Cần ít nhất 3 ảnh train/OK.

**Tiny U-Net:** phân vùng có giám sát, huấn luyện cục bộ bằng ảnh và mask. Có suy luận chia mảnh để giữ độ phân giải.
""")
    example = next((s for s in samples if s.label == 1), samples[0])
    image = read_image(example.image)
    result = inspect(image, ClassicalDetector(), InspectionConfig())
    left, right = st.columns(2)
    left.image(image, caption="Ảnh đầu vào minh họa", use_column_width=True, clamp=True)
    right.image(result.overlay, caption="Vùng được phát hiện và đo", use_column_width=True)


def acquisition_page():
    st.title("Thiết kế thu ảnh")
    st.write("Tính lượng chi tiết mà camera có thể lấy mẫu trước khi chọn thuật toán.")
    a, b = st.columns(2)
    with a:
        fov = st.number_input("Chiều rộng vùng quan sát (mm)", .001, 100000., 100., key="optics_fov")
        pixels = st.number_input("Số pixel theo chiều rộng", 8, 100000, 5000, key="optics_pixels")
        scratch = st.number_input("Bề rộng xước nhỏ nhất (mm)", .000001, 1000., .1, format="%.4f", key="optics_scratch")
    with b:
        speed = st.number_input("Tốc độ bề mặt (mm/s)", 0., 100000., 200., key="optics_speed")
        blur = st.number_input("Ngân sách nhòe chuyển động (px)", .05, 10., .5, key="optics_blur")
        resized = st.number_input("Chiều rộng ảnh đưa vào mô hình (px)", 8, 100000, 1000, key="optics_resized")
    plan = acquisition_plan(fov, int(pixels), scratch, speed, blur)
    a, b, c = st.columns(3)
    a.metric("Lấy mẫu tại bề mặt", f"{plan['mm_per_pixel']:.5f} mm/px")
    b.metric("Bề rộng xước trên ảnh gốc", f"{plan['pixels_across_scratch']:.2f} px")
    c.metric("Phơi sáng theo ngân sách nhòe", "Vật đứng yên" if speed == 0 else f"≤ {plan['max_exposure_us']:.1f} µs")
    after = plan["pixels_across_scratch"] * resized / pixels
    st.write(f"Sau khi resize về **{resized:,} px**, vết xước còn khoảng **{after:.2f} px** theo chiều rộng.")
    st.caption("Đây là phép tính lấy mẫu và chuyển động. Độ phân giải thật còn phụ thuộc ống kính, tương phản, độ nét và nhiễu; công cụ chưa mô phỏng các yếu tố đó.")
    st.subheader("Bảng thử ánh sáng nên thực hiện")
    st.dataframe(pd.DataFrame([
        ["Bright field", "Quan sát biến đổi phản xạ trên bề mặt", "Chụp mẫu tốt, xước sáng và xước tối"],
        ["Dark field", "Làm nổi tán xạ tại vết xước", "Đổi hướng chiếu để kiểm tra phụ thuộc hướng"],
        ["Diffuse", "Giảm vùng chói, quan sát nền", "So sánh tương phản lỗi với ánh sáng có hướng"],
        ["Nhiều hướng", "Tăng khả năng quan sát", "Chụp cùng sản phẩm, giữ nguyên vị trí camera và vật"],
    ], columns=["Cách chiếu", "Mục đích", "Thí nghiệm"]), hide_index=True, use_container_width=True)
    recipe = {"fov_mm": fov, "width_px": pixels, "min_scratch_width_mm": scratch,
              "speed_mm_s": speed, "blur_budget_px": blur, **{k: v for k, v in plan.items() if np.isfinite(v)}}
    st.download_button("Tải thiết kế thu ảnh", json_text(recipe), "acquisition.json", "application/json")


def dataset_page(root, samples):
    st.title("Dữ liệu & huấn luyện")
    st.caption(str(root))
    table = pd.DataFrame([{"image": s.image.relative_to(root).as_posix(), "label": "NG" if s.label else "OK",
                           "group": s.group, "split": s.split, "mask": s.mask.name if s.mask else ""} for s in samples])
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.download_button("Tải manifest.csv", (root / "manifest.csv").read_bytes(), "manifest.csv", "text/csv")
    if st.button("Kiểm tra ảnh, mask và rò rỉ dữ liệu", key="audit"):
        with st.spinner("Đang đọc và kiểm tra từng ảnh..."):
            report = audit_dataset(samples)
        st.success("Đã kiểm tra nhóm dữ liệu, ảnh trùng nội dung giữa các tập, kích thước và nhãn mask.")
        st.json(report)
    st.caption("Group đại diện cho đơn vị phải giữ chung một tập: sản phẩm, chuỗi chụp hoặc lô. Kiểm tra ảnh trùng hiện tại phát hiện trùng chính xác; ảnh gần trùng vẫn cần rà soát.")
    a, b = st.columns(2)
    with a:
        st.subheader("Học từ ảnh tốt")
        good = [s for s in samples if s.split == "train" and s.label == 0]
        st.write(f"Có **{len(good)}** ảnh train/OK. Ảnh cần cùng kích thước và đã căn chỉnh.")
        st.caption("Mô hình này là baseline thống kê tại từng vị trí; không phải PatchCore hoặc PaDiM.")
        if st.button("Huấn luyện tham chiếu ảnh tốt", key="train_reference"):
            with st.spinner("Đang kiểm tra dữ liệu và học ảnh tốt..."):
                audit_dataset(samples)
                model = NormalReferenceDetector.fit(read_image(s.image) for s in good)
                st.session_state.reference = model
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                model.save(ARTIFACTS / "models" / f"reference_{stamp}.npz")
            st.success(f"Đã học từ {model.count} ảnh. Chọn 'Tham chiếu ảnh tốt' ở thanh bên để sử dụng.")
        if "reference" in st.session_state:
            st.download_button("Tải mô hình tham chiếu", st.session_state.reference.to_bytes(), "reference.npz", "application/octet-stream")
    with b:
        st.subheader("Huấn luyện Tiny U-Net")
        st.write("Dùng ảnh train và mask; chọn checkpoint theo loss trên các crop cố định của val. Tập test được giữ riêng.")
        epochs = st.number_input("Số epoch", 1, 100, 6, key="epochs")
        st.caption("Bản này chạy CPU, tăng tương phản cục bộ theo thang cố định, patch 128 px, BCE + Dice; suy luận ghép mảnh 256 px chồng lấn 32 px. Mô hình nhỏ phục vụ nghiên cứu ban đầu.")
        if st.button("Huấn luyện U-Net", key="train_unet"):
            from scratchlab.deep import UNetDetector, train_unet
            audit_dataset(samples)
            progress = st.progress(0.)
            status = st.empty()
            def update(row):
                progress.progress(row["epoch"] / epochs)
                status.write(f"Epoch {row['epoch']}/{epochs} · train loss {row['train_loss']:.4f} · val loss {row['val_loss']:.4f}")
            path = ARTIFACTS / "models" / f"unet_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.pt"
            metadata = train_unet(samples, path, int(epochs), progress=update)
            st.session_state.unet_bytes = path.read_bytes()
            st.session_state.unet = UNetDetector.from_bytes(st.session_state.unet_bytes)
            st.session_state.training_history = metadata["history"]
            st.success(f"Đã lưu checkpoint epoch {metadata['best_epoch']}. Chọn 'Tiny U-Net' để thử và chọn ngưỡng trên val.")
        if "unet_bytes" in st.session_state:
            st.download_button("Tải checkpoint U-Net", st.session_state.unet_bytes, "tiny_unet.pt", "application/octet-stream")
        if "training_history" in st.session_state:
            st.line_chart(pd.DataFrame(st.session_state.training_history).set_index("epoch")[["train_loss", "val_loss"]])


def annotation_page(root, samples):
    from scratchlab.annotation import mask_editor
    st.title("Gán nhãn vùng xước")
    st.write("Vẽ mask theo hình dạng xước. Nhãn QA cho biết cả sản phẩm đạt hay không đạt theo tiêu chuẩn của bạn.")
    labels = [f"{i + 1:04d} · {s.split} · {s.image.relative_to(root).as_posix()}" for i, s in enumerate(samples)]
    selected = st.selectbox("Ảnh cần gán nhãn", labels, key="annotation_image")
    chosen = labels.index(selected)
    sample = samples[chosen]
    image = read_image(sample.image)
    initial = read_mask(sample, image.shape)
    if initial is None:
        initial = np.zeros(image.shape, np.uint8)
    identity = hashlib.sha256(str(sample.image).encode() + image.tobytes() + initial.tobytes()).hexdigest()
    mask = mask_editor(image, initial, identity)
    st.caption("Mask hiện có được nạp sẵn. Sau khi vẽ hoặc tẩy, bấm 'Gửi mask' trong khung để ứng dụng nhận thay đổi.")
    label_choice = st.selectbox("Nhãn QA của sản phẩm", ["OK — đạt", "NG — không đạt"], index=sample.label,
                                key=f"annotation_label_{sample.image.name}")
    label = int(label_choice.startswith("NG"))
    selected_mask = mask if mask is not None else initial
    st.download_button("Tải mask PNG", png_bytes(selected_mask * 255), f"{sample.image.stem}_mask.png", "image/png")
    if st.button("Lưu nhãn vào bộ dữ liệu", key="save_annotation"):
        backup = save_annotation(root, sample, selected_mask, label)
        for key in ("reference", "unet", "unet_bytes", "evaluation", "sweep", "training_history"):
            st.session_state.pop(key, None)
        st.success(f"Đã lưu mask và cập nhật manifest. Bản manifest trước khi sửa: {backup.name}")
        st.info("Nếu đã huấn luyện mô hình, cần huấn luyện và đánh giá lại sau khi thay đổi nhãn.")


def show_result(result):
    a, b, c, d = st.columns(4)
    a.metric("Quyết định", {"OK": "ĐẠT", "NG": "KHÔNG ĐẠT", "REVIEW": "KIỂM TRA LẠI"}[result.decision])
    b.metric("Vùng nghi ngờ", len(result.defects))
    c.metric("Vùng vượt chuẩn", sum(item["reject"] for item in result.defects))
    d.metric("Xử lý ảnh", f"{result.timings_ms['total']:.1f} ms")
    if result.review_reasons:
        st.warning(" · ".join(result.review_reasons))
    a, b, c = st.columns(3)
    a.image(result.overlay, caption="Đỏ: vượt chuẩn · Vàng: dấu vết dưới chuẩn", use_column_width=True)
    heat = cv2.cvtColor(cv2.applyColorMap((result.score * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    b.image(heat, caption="Bản đồ điểm: thang cố định 0–1", use_column_width=True)
    c.image(result.mask, caption="Mask sau lọc diện tích", use_column_width=True, clamp=True)
    if result.defects:
        st.dataframe(pd.DataFrame(result.defects), hide_index=True, use_container_width=True)
    else:
        st.info("Chưa tìm thấy vùng vượt ngưỡng và diện tích lọc hiện tại.")
    st.caption("Chiều dài là tổng đường tâm gồm các nhánh; bề rộng trung bình xấp xỉ diện tích/chiều dài. Các số đo phản ánh vùng nhìn thấy trên ảnh 2D, cần đối chứng trước khi dùng làm phép đo QA.")
    st.download_button("Tải báo cáo + ảnh + mask (.zip)", inspection_zip(result), "inspection.zip", "application/zip", key="inspection_download")
    with st.expander("Độ nét, sáng và thời gian từng bước"):
        st.json({"quality": result.quality, "timings_ms": result.timings_ms})


def inspection_page(samples, detector, config):
    st.title("Thử nghiệm trên ảnh")
    if detector is None:
        st.info("Huấn luyện tại 'Dữ liệu & huấn luyện' hoặc nạp mô hình ở thanh bên.")
        return
    source = st.radio("Nguồn ảnh", ["Ảnh trong bộ dữ liệu", "Tải ảnh", "Nhiều hướng chiếu"], horizontal=True, key="image_source")
    if source == "Ảnh trong bộ dữ liệu":
        default = next((i for i, s in enumerate(samples) if s.split == "test" and s.label == 1), 0)
        labels = [f"{i + 1:04d} · {s.split} · {'NG' if s.label else 'OK'} · {s.image.name}" for i, s in enumerate(samples)]
        selected = st.selectbox("Chọn ảnh", labels, index=default, key="inspection_image")
        index = labels.index(selected)
        image = read_image(samples[index].image)
        st.image(image, caption=f"Ảnh gốc · {image.shape[1]} × {image.shape[0]} px", use_column_width=True, clamp=True)
        result = inspect(image, detector, config)
    elif source == "Tải ảnh":
        upload = st.file_uploader("Ảnh PNG, JPEG, BMP hoặc TIFF", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"], key="single_upload")
        if upload is None:
            st.info("Chọn ảnh để xem kết quả với cấu hình hiện tại.")
            return
        image = decode_image(upload.getvalue())
        st.image(image, caption=f"Ảnh gốc · {image.shape[1]} × {image.shape[0]} px", use_column_width=True, clamp=True)
        result = inspect(image, detector, config)
    else:
        st.write("Nạp từ 2 đến 8 ảnh của cùng một sản phẩm, đã căn chỉnh và cùng kích thước. Hệ thống lấy điểm lớn nhất ở mỗi pixel để kết hợp khả năng quan sát.")
        uploads = st.file_uploader("Các ảnh theo hướng chiếu", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"], accept_multiple_files=True, key="multiview_upload")
        if len(uploads) < 2:
            return
        if len(uploads) > 8:
            raise ValueError("Mỗi lần kết hợp tối đa 8 ảnh.")
        if detector.name == "normal_reference":
            st.info("Tham chiếu ảnh tốt hiện chỉ dành cho một điều kiện chiếu sáng. Hãy dùng xử lý ảnh truyền thống hoặc U-Net đã học các hướng chiếu này.")
            return
        started = time.perf_counter()
        images = [decode_image(upload.getvalue()) for upload in uploads]
        if len({image.shape for image in images}) != 1:
            raise ValueError("Các ảnh nhiều hướng phải cùng kích thước và đã căn chỉnh.")
        fused = np.maximum.reduce([detector.score(image) for image in images])
        elapsed = (time.perf_counter() - started) * 1000
        result = inspect_from_score(images[0], fused, config, f"{detector.name}_multiview_max", elapsed)
        result.provenance = {"fusion": "pixelwise_max", "detector": detector_description(detector),
                             "views": [{"name": upload.name, "sha256": hashlib.sha256(upload.getvalue()).hexdigest()} for upload in uploads]}
        if config.min_focus_variance and any(quality_stats(image)["focus_variance"] < config.min_focus_variance for image in images):
            result.decision = "REVIEW"
            result.review_reasons = sorted(set(result.review_reasons + ["Có hướng chiếu không đạt ngưỡng độ nét."]))
        st.caption("Ảnh phủ vùng dùng hướng đầu tiên làm nền. Kết hợp max có thể tăng cả khả năng phát hiện lẫn báo nhầm; cần đánh giá riêng trên bộ ảnh nhiều hướng.")
    show_result(result)


def evaluation_page(samples, detector, config):
    st.title("Đánh giá & tối ưu")
    if detector is None:
        st.info("Cần huấn luyện hoặc nạp mô hình trước khi đánh giá.")
        return
    st.write("Chọn ngưỡng bằng val, sau đó giữ cấu hình để đánh giá test. Nhãn QA phải tương ứng với vùng kiểm tra và tiêu chuẩn đang áp dụng.")
    st.info("REVIEW được tính riêng và cần người kiểm tra. Chỉ sản phẩm lỗi bị trả OK mới tính là bỏ sót; REVIEW không được tính thành phát hiện NG tự động.")
    split = st.radio("Tập đánh giá", ["val", "test"], horizontal=True, index=0, key="eval_split")
    if st.button("Chạy đánh giá", key="run_evaluation"):
        with st.spinner("Đang kiểm tra dữ liệu và xử lý từng ảnh..."):
            audit_dataset(samples)
            metrics, table = evaluate(samples, detector, config, split)
        st.session_state.evaluation = (metrics, table)
    if "evaluation" in st.session_state:
        metrics, table = st.session_state.evaluation
        st.caption(f"Lần chạy đã lưu: {metrics['algorithm']} · {metrics['split']} · ngưỡng {metrics['config']['threshold']:.2f}. Thay đổi cấu hình cần chạy lại.")
        a, b, c, d = st.columns(4)
        a.metric("Recall NG tự động", percent(metrics["auto_recall"]))
        b.metric("Bỏ sót", percent(metrics["miss_rate"]))
        c.metric("Loại nhầm", percent(metrics["false_reject_rate"]))
        d.metric("Cần kiểm tra lại", percent(metrics["review_rate"]))
        a, b, c = st.columns(3)
        a.metric("IoU pixel gộp", percent(metrics["pixel_iou"]))
        b.metric("Dice pixel gộp", percent(metrics["pixel_dice"]))
        c.metric("P95 pipeline", f"{metrics['p95_pipeline_ms']:.1f} ms")
        st.caption("Thời gian offline, chưa gồm camera, giao diện và PLC. IoU/Dice chỉ tính các ảnh có mask hoặc nhãn OK được xem là mask rỗng khi thiếu mask.")
        matrix = pd.DataFrame([[metrics["TN"], metrics["FP"], metrics["review_OK"]],
                               [metrics["FN"], metrics["TP"], metrics["review_NG"]]],
                              index=["Thực tế OK", "Thực tế NG"], columns=["Trả OK", "Trả NG", "REVIEW"])
        st.dataframe(matrix, use_container_width=True)
        problems = st.checkbox("Chỉ xem lỗi và trường hợp cần kiểm tra lại", value=False, key="eval_problems")
        visible = table[(table.decision == "REVIEW") | ((table.label == 1) & (table.decision == "OK")) | ((table.label == 0) & (table.decision == "NG"))] if problems else table
        st.dataframe(visible, hide_index=True, use_container_width=True)
        a, b = st.columns(2)
        a.download_button("Tải chỉ số JSON", json_text(metrics), "metrics.json", "application/json")
        b.download_button("Tải kết quả từng ảnh CSV", table.to_csv(index=False).encode("utf-8-sig"), "predictions.csv", "text/csv")
    st.subheader("So sánh ngưỡng trên val")
    text = st.text_input("Các ngưỡng, ngăn cách bằng dấu phẩy", "0.04, 0.08, 0.12, 0.2, 0.3, 0.45, 0.6, 0.8", key="sweep_thresholds")
    if st.button("Quét ngưỡng trên val", key="run_sweep"):
        try:
            thresholds = sorted({float(value.strip()) for value in text.split(",")})
        except ValueError as exc:
            raise ValueError("Danh sách ngưỡng cần là các số, ví dụ 0.08, 0.12, 0.2.") from exc
        if not thresholds or len(thresholds) > 30:
            raise ValueError("Cần từ 1 đến 30 ngưỡng.")
        with st.spinner("Tính bản đồ điểm một lần cho mỗi ảnh rồi so sánh ngưỡng..."):
            audit_dataset(samples)
            sweep = sweep_thresholds(samples, detector, config, thresholds)
        st.session_state.sweep = sweep
    if "sweep" in st.session_state:
        sweep = st.session_state.sweep
        st.line_chart(sweep.set_index("threshold")[["auto_recall", "miss_rate", "false_reject_rate", "review_rate"]])
        st.dataframe(sweep, hide_index=True, use_container_width=True)
        st.download_button("Tải bảng so sánh ngưỡng", sweep.to_csv(index=False).encode("utf-8-sig"), "thresholds_val.csv", "text/csv")
    st.download_button("Tải cấu hình hiện tại", json_text(asdict(config)), "inspection_config.json", "application/json")


def guide_page():
    st.title("Hướng dẫn nghiên cứu")
    st.markdown("""
**Thực hành 1 — Khả năng quan sát.** Mở Thiết kế thu ảnh, đổi chiều rộng ảnh từ 5.000 xuống 1.000 px. Ghi lại bề rộng xước trước và sau resize.

**Thực hành 2 — Baseline.** Dùng xử lý ảnh truyền thống. So sánh ngưỡng và kích thước kernel trên cùng tập val; lưu cấu hình và báo cáo.

**Thực hành 3 — Nhãn.** Vẽ mask trên ảnh, phân biệt vùng có xước với nhãn đạt/không đạt của toàn sản phẩm. Mỗi sản phẩm hoặc chuỗi chụp thuộc đúng một group.

**Thực hành 4 — Học từ ảnh tốt.** Huấn luyện tham chiếu, thử một ảnh đúng vị trí rồi một ảnh bị dịch chuyển. Quan sát sự nhạy với căn chỉnh.

**Thực hành 5 — Segmentation.** Huấn luyện U-Net, xem đường loss, chọn ngưỡng trên val và đánh giá test. So sánh với baseline tại cùng mức loại nhầm.

**Thực hành 6 — Đo.** Bật mm/pixel sau khi hiệu chuẩn bằng mẫu chuẩn trong cùng mặt phẳng. So sánh đường tâm và bề rộng ước lượng với phép đo đối chứng.

**Thực hành 7 — Nhiều hướng chiếu.** Chụp cùng sản phẩm ở nhiều hướng, giữ cố định hình học. So sánh kết quả từng ảnh với phép kết hợp max.

**Thực hành 8 — Độ bền.** Dùng lô vật liệu hoặc ca sản xuất mới làm test. Phân tích riêng xước nhỏ, xước mờ, vùng chói và vân hợp lệ.
""")
    st.subheader("Quy ước bộ dữ liệu")
    st.code("image,mask,label,group,split\nimages/a.png,masks/a.png,1,product_001,train\nimages/b.png,,0,product_002,val\nimages/c.png,masks/c.png,1,product_003,test", language="csv")
    st.write("Đường dẫn tương đối với thư mục dữ liệu. Label 0 = OK, 1 = NG. Mask nền 0, vùng xước > 0 và cùng kích thước ảnh. Ảnh OK thiếu mask được xem là không có vùng xước; hãy cung cấp mask nếu có dấu vết được chấp nhận.")
    st.subheader("Giới hạn và mở rộng")
    st.write("Ảnh được xử lý ở độ phân giải gốc. Ảnh uint16 hiện được chia 257 để đưa về uint8; dữ liệu camera 10/12-bit cần quy đổi có hiệu chuẩn trước. Giao diện xử lý ảnh tĩnh; kết nối camera công nghiệp, tự căn chỉnh, đo chiều sâu và PLC là các phần mở rộng trong tài liệu thiết kế.")
    st.write("Các mô hình trong bản này: morphology đa kích thước, tham chiếu thống kê, Tiny U-Net. PatchCore/EfficientAD là hướng tích hợp tiếp theo; kết quả hiện tại không được gắn tên các phương pháp đó.")
    st.caption("Tài liệu kỹ thuật: README.md · docs/THIET_KE.md · docs/THUC_HANH.md")


def main():
    st.sidebar.title("Scratch Inspection Lab")
    st.sidebar.caption(f"Phòng thí nghiệm kiểm tra bề mặt · v{__version__}")
    pages = ["Tổng quan", "Thiết kế thu ảnh", "Dữ liệu & huấn luyện", "Gán nhãn", "Thử nghiệm trên ảnh", "Đánh giá & tối ưu", "Hướng dẫn"]
    page = st.sidebar.radio("Không gian làm việc", pages, key="page")
    try:
        root = dataset_root()
        if st.session_state.get("active_dataset") != str(root):
            for key in ("reference", "unet", "unet_bytes", "training_history", "evaluation", "sweep", "reference_upload_hash", "unet_upload_hash"):
                st.session_state.pop(key, None)
            st.session_state.active_dataset = str(root)
        samples = load_manifest(root)
        algorithm, detector, config = configure()
        st.sidebar.caption("Điểm của các thuật toán có ý nghĩa khác nhau; chọn ngưỡng riêng trên val.")
        if page == "Tổng quan":
            overview(samples)
        elif page == "Thiết kế thu ảnh":
            acquisition_page()
        elif page == "Dữ liệu & huấn luyện":
            dataset_page(root, samples)
        elif page == "Gán nhãn":
            annotation_page(root, samples)
        elif page == "Thử nghiệm trên ảnh":
            inspection_page(samples, detector, config)
        elif page == "Đánh giá & tối ưu":
            evaluation_page(samples, detector, config)
        else:
            guide_page()
    except (ValueError, FileNotFoundError, OSError, KeyError, RuntimeError) as exc:
        st.error(str(exc))
    except ImportError as exc:
        st.error(f"Thiếu thư viện: {exc}. Với U-Net, cài thêm: python -m pip install '.[deep]'")


if __name__ == "__main__":
    main()
