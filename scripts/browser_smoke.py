"""Optional browser verification; uses installed Chrome/Edge, without downloading a browser."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / ".test-tools").is_dir():
    sys.path.insert(0, str(ROOT / ".test-tools"))

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def main():
    output = ROOT / "artifacts" / "browser"
    output.mkdir(parents=True, exist_ok=True)
    browsers = [Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
                Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")]
    executable = next((path for path in browsers if path.is_file()), None)
    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(executable) if executable else None, headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1100}, device_scale_factor=1)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto("http://127.0.0.1:8501", wait_until="networkidle")
        expect(page.get_by_role("heading", name="Từ ảnh bề mặt đến quyết định chất lượng")).to_be_visible(timeout=30000)
        expect(page.get_by_text("Vùng được phát hiện và đo", exact=True)).to_be_visible(timeout=15000)
        page.wait_for_function("!Array.from(document.querySelectorAll('[data-testid=stStatusWidget]')).some(e=>e.textContent.includes('RUNNING'))")
        page.screenshot(path=str(output / "overview.png"), full_page=True)

        page.get_by_text("Gán nhãn", exact=True).click()
        expect(page.get_by_role("heading", name="Gán nhãn vùng xước")).to_be_visible(timeout=15000)
        frame = page.frame_locator("iframe[title*='scratch_mask_editor']")
        canvas = frame.locator("#view")
        expect(canvas).to_be_visible(timeout=15000)
        expect(canvas).to_have_attribute("width", "384")
        frame.get_by_role("button", name="Xóa hết", exact=True).click()
        box = canvas.bounding_box()
        page.mouse.move(box["x"] + 45, box["y"] + 65)
        page.mouse.down()
        page.mouse.move(box["x"] + 160, box["y"] + 90, steps=20)
        page.mouse.up()
        frame.get_by_role("button", name="Gửi mask", exact=True).click()
        # A backend rerun follows the component value; wait for the download to reflect it.
        page.wait_for_timeout(1200)
        with page.expect_download() as download:
            page.get_by_role("button", name="Tải mask PNG", exact=True).click()
        mask_file = output / "drawn_mask.png"
        download.value.save_as(str(mask_file))
        mask = cv2.imdecode(np.frombuffer(mask_file.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        assert mask.shape == (256, 384) and np.count_nonzero(mask) > 200
        page.screenshot(path=str(output / "annotation.png"), full_page=True)

        page.get_by_text("Thử nghiệm trên ảnh", exact=True).click()
        expect(page.get_by_role("heading", name="Thử nghiệm trên ảnh", exact=True)).to_be_visible(timeout=15000)
        expect(page.get_by_text("KHÔNG ĐẠT", exact=True)).to_be_visible(timeout=15000)
        with page.expect_download() as download:
            page.get_by_role("button", name="Tải báo cáo + ảnh + mask (.zip)", exact=True).click()
        download.value.save_as(str(output / "inspection.zip"))
        page.wait_for_function("!Array.from(document.querySelectorAll('[data-testid=stStatusWidget]')).some(e=>e.textContent.includes('RUNNING'))")
        page.locator("section.main").evaluate("element => element.scrollTop = 0")
        page.screenshot(path=str(output / "inspection.png"), full_page=True)
        assert not errors, errors
        browser.close()
    print(json.dumps({"browser_errors": errors, "drawn_foreground_pixels": int(np.count_nonzero(mask)),
                      "screenshots": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
