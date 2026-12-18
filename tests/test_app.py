from streamlit.testing.v1 import AppTest


def test_pages_and_classical_evaluation_are_usable():
    app = AppTest.from_file("app.py", default_timeout=45).run()
    assert not app.exception and not app.error
    for page in ["Thiết kế thu ảnh", "Dữ liệu & huấn luyện", "Gán nhãn", "Thử nghiệm trên ảnh", "Đánh giá & tối ưu", "Hướng dẫn"]:
        app.radio(key="page").set_value(page).run()
        assert not app.exception and not app.error, page
    app.radio(key="page").set_value("Đánh giá & tối ưu").run()
    app.button(key="run_evaluation").click().run()
    assert not app.exception and not app.error
    assert app.session_state.evaluation[0]["TP"] == 6
    app.button(key="run_sweep").click().run()
    assert not app.exception and not app.error
    assert len(app.session_state.sweep) == 8


def test_reference_can_be_trained_and_used_from_ui():
    app = AppTest.from_file("app.py", default_timeout=45).run()
    app.radio(key="page").set_value("Dữ liệu & huấn luyện").run()
    app.button(key="train_reference").click().run()
    assert not app.exception and not app.error
    assert app.session_state.reference.count == 24
    app.selectbox(key="algorithm").set_value("Tham chiếu ảnh tốt").run()
    app.radio(key="page").set_value("Thử nghiệm trên ảnh").run()
    assert not app.exception and not app.error
    assert app.metric[0].value == "KHÔNG ĐẠT"
