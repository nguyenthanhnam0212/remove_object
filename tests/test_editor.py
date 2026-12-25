"""Editor logic without a window: drags go straight to the handlers."""

import asyncio
import time
import types

import flet as ft
import numpy as np
import pytest

import inpaint
import main


@pytest.fixture
def editor():
    page = types.SimpleNamespace(services=[], add=lambda *a: None, update=lambda *a: None)
    page.dialogs = []
    page.show_dialog = page.dialogs.append
    ed = main.Editor(page)
    for control in (ed.canvas, ed.save_box):
        object.__setattr__(control, "update", lambda: None)
    ed.load(main.encode(np.full((300, 400, 3), 90, np.uint8), "PNG"), "a.png")
    ed.resized(types.SimpleNamespace(width=800, height=600))  # shown at 2x
    return ed


def drag(ed, tool, *points):
    ed.tool.selected = {tool}  # a set, as Flet delivers it after a click
    events = [types.SimpleNamespace(local_position=ft.Offset(x, y)) for x, y in points]
    ed.drag_start(events[0])
    for e in events[1:]:
        ed.drag_move(e)
    asyncio.run(ed.drag_end(events[-1]))


def test_brush_erase_and_box(editor):
    assert editor.mode == "brush"
    assert [s.value for s in editor.tool.segments] == ["brush", "erase", "box"]

    drag(editor, "brush", (100, 100), (200, 100), (300, 100))
    assert editor.mask[50, 50:150].all() and not editor.mask[80].any()
    assert not editor.remove_btn.disabled

    drag(editor, "erase", (200, 60), (200, 140))
    assert not editor.mask[50, 100] and editor.mask[50, 60]

    editor.clear(None)
    drag(editor, "brush", (400, 300))  # a single click paints a dot
    assert editor.mask[150, 200]

    editor.clear(None)
    drag(editor, "box", (100, 100), (300, 300))
    assert editor.mask[60:140, 60:140].any() and not editor.mask[200:].any()


def test_remove_then_undo(editor, monkeypatch):
    monkeypatch.setattr(inpaint, "remove", lambda image, mask, on_step: np.where(mask[..., None], 0, image).astype(np.uint8))
    drag(editor, "brush", (100, 100), (200, 100))
    asyncio.run(editor.remove(None))
    assert editor.image[50, 60].sum() == 0 and not editor.mask.any()
    assert editor.fill == 1
    editor.undo(None)
    assert editor.fill == 0
    assert (editor.image == 90).all()


def test_open_replaces_image_and_bad_file_keeps_it(editor):
    def choose(name, data):
        async def pick(**kwargs):
            return [types.SimpleNamespace(name=name, bytes=data)]

        object.__setattr__(editor.picker, "pick_files", pick)
        asyncio.run(editor.open(None))

    choose("ảnh.png", main.encode(np.full((50, 60, 3), 7, np.uint8), "PNG"))
    assert editor.image.shape == (50, 60, 3) and editor.name == "ảnh.png"
    choose("x.jpg", b"not an image")
    assert editor.image.shape == (50, 60, 3) and "Không mở được" in editor.page.dialogs[-1].content


def test_area_click_opens_picker_only_without_image(editor):
    calls = []

    async def pick(**kwargs):
        calls.append(1)
        return []

    object.__setattr__(editor.picker, "pick_files", pick)
    asyncio.run(editor.area_click(None))
    assert not calls
    asyncio.run(editor.open(None))  # the button still works
    assert len(calls) == 1
    editor.image = None
    asyncio.run(editor.area_click(None))
    assert len(calls) == 2


def test_failed_removal_is_reported_and_unlocks(editor, monkeypatch):
    def fail(image, mask, on_step):
        raise RuntimeError("hỏng")

    monkeypatch.setattr(inpaint, "remove", fail)
    drag(editor, "brush", (100, 100), (200, 100))
    asyncio.run(editor.remove(None))
    assert "hỏng" in editor.page.dialogs[-1].content
    assert not editor.busy and editor.mask.any() and editor.fill == 0


def test_save_button_fills_left_to_right(editor, monkeypatch):
    fills = []
    object.__setattr__(editor.save_box, "update", lambda: fills.append(editor.fill))

    def slow(image, mask, on_step):
        for i in range(2):
            on_step(i, 2)
            time.sleep(0.35)
        return image

    monkeypatch.setattr(inpaint, "remove", slow)
    drag(editor, "brush", (100, 100), (200, 100))
    asyncio.run(editor.remove(None))
    assert fills == sorted(fills) and fills[-1] > 0.5 and max(fills) < 1
    assert editor.fill == 1
