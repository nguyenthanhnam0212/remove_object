import flet.testing as ftt


async def test_start_screen(flet_app: ftt.FletTestApp):
    """Needs the Flutter SDK. Run with `uv run flet test`."""
    tester = flet_app.tester
    await tester.pump_and_settle()
    for label in ("Chọn ảnh", "Khoanh vùng", "Xóa vật thể", "Lưu ảnh"):
        assert (await tester.find_by_text(label)).count == 1
