import asyncio
import io
import math
import time
from collections import deque
from pathlib import Path

import cv2
import flet as ft
import flet.canvas as cv
import numpy as np
from PIL import Image, ImageOps

import inpaint

ORANGE = "#FF6A35"
PREVIEW = 1600  # longest side of the picture sent to the UI


def encode(array, fmt):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, fmt, **({"quality": 92} if fmt == "JPEG" else {"compress_level": 1}))
    return buf.getvalue()


def shrink(array, interpolation):
    h, w = array.shape[:2]
    s = min(1, PREVIEW / max(h, w))
    return cv2.resize(array, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interpolation)


class Editor:
    def __init__(self, page: ft.Page):
        self.page = page
        self.image = self.mask = None
        self.name = ""
        self.history = deque(maxlen=10)
        self.points = []  # current drag, in view coordinates
        self.busy = self.picking = False
        self.area = (0, 0)

        self.picker = ft.FilePicker()
        page.services.append(self.picker)

        self.photo = ft.Image(src=b"", fit=ft.BoxFit.FILL, gapless_playback=True, semantics_label="Ảnh đang sửa")
        self.overlay = ft.Image(src=b"", fit=ft.BoxFit.FILL, gapless_playback=True, exclude_from_semantics=True)
        self.canvas = cv.Canvas(expand=True)
        self.stage = ft.GestureDetector(
            key="stage",
            visible=False,
            mouse_cursor=ft.MouseCursor.PRECISE,
            drag_interval=15,
            on_pan_down=self.drag_start,
            on_pan_update=self.drag_move,
            on_pan_end=self.drag_end,
            on_pan_cancel=self.drag_end,
            content=ft.Stack([self.photo, self.overlay, self.canvas], fit=ft.StackFit.EXPAND),
        )
        self.hint = ft.Text("Bấm vào đây để chọn ảnh", size=18)

        self.open_btn = ft.FilledButton("Chọn ảnh", icon=ft.Icons.IMAGE, on_click=self.open)
        self.tool = ft.SegmentedButton(
            selected={"brush"},
            segments=[
                ft.Segment("brush", icon=ft.Icons.BRUSH, label="Cọ"),
                ft.Segment("erase", icon=ft.Icons.AUTO_FIX_OFF, label="Tẩy"),
                ft.Segment("box", icon=ft.Icons.HIGHLIGHT_ALT, label="Khoanh vùng"),
            ],
            show_selected_icon=False,
            direction=ft.Axis.VERTICAL,
            style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=8)),
        )
        self.size = ft.Slider(min=5, max=100, value=30, tooltip="Cỡ cọ / tẩy")
        self.clear_btn = ft.OutlinedButton("Bỏ chọn", icon=ft.Icons.DESELECT, on_click=self.clear)
        self.remove_btn = ft.FilledButton("Xóa vật thể", icon=ft.Icons.AUTO_FIX_HIGH, on_click=self.remove)
        self.undo_btn = ft.OutlinedButton("Hoàn tác", icon=ft.Icons.UNDO, on_click=self.undo)
        self.save_btn = ft.OutlinedButton("Lưu ảnh", icon=ft.Icons.SAVE, on_click=self.save)
        self.save_box = ft.Container(self.save_btn, border_radius=100)  # its background is the progress bar
        self.fill = 0  # how much of the save button is orange, 0 to 1

        area = ft.Container(
            expand=True,
            alignment=ft.Alignment.CENTER,
            bgcolor="#000000",
            on_size_change=self.resized,
            on_click=self.area_click,
            content=ft.Stack([self.hint, self.stage], alignment=ft.Alignment.CENTER),
        )
        viewer = ft.Column(expand=True, controls=[area])
        panel = ft.Column(
            width=240,
            spacing=12,
            scroll=ft.ScrollMode.AUTO,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            controls=[
                self.open_btn,
                ft.Divider(),
                ft.Text("Chọn vùng cần xóa", weight=ft.FontWeight.BOLD),
                self.tool,
                ft.Text("Cỡ cọ / tẩy"),
                self.size,
                self.clear_btn,
                ft.Divider(),
                self.remove_btn,
                self.undo_btn,
                self.save_box,
            ],
        )
        page.add(ft.SafeArea(expand=True, content=ft.Row(
            expand=True,
            spacing=16,
            vertical_alignment=ft.CrossAxisAlignment.STRETCH,
            controls=[viewer, panel],
        )))
        self.refresh()

    # ---- view ----
    def refresh(self):
        ready = self.image is not None and not self.busy
        selected = ready and bool(self.mask.any())
        self.open_btn.disabled = self.busy
        self.tool.disabled = self.size.disabled = self.save_btn.disabled = not ready
        self.clear_btn.disabled = self.remove_btn.disabled = not selected
        self.undo_btn.disabled = not (ready and self.history)
        self.page.update()

    def set_fill(self, value):
        self.fill = value
        self.save_box.gradient = ft.LinearGradient(
            begin=ft.Alignment.CENTER_LEFT, end=ft.Alignment.CENTER_RIGHT,
            colors=[ORANGE, ORANGE, ft.Colors.TRANSPARENT, ft.Colors.TRANSPARENT], stops=[0, value, value, 1],
        ) if value else None
        self.save_btn.style = ft.ButtonStyle(color="#FFFFFF") if value else None  # orange text would vanish

    def show_photo(self):
        self.photo.src = encode(shrink(self.image, cv2.INTER_AREA), "JPEG")
        self.show_mask()

    def show_mask(self):
        small = shrink(self.mask.astype(np.uint8), cv2.INTER_NEAREST).astype(bool)
        rgba = np.zeros((*small.shape, 4), np.uint8)
        rgba[small] = (255, 0, 60, 130)
        self.overlay.src = encode(rgba, "PNG")
        self.canvas.shapes = []

    def layout(self):
        if self.image is None or not all(self.area):
            return
        h, w = self.image.shape[:2]
        scale = min(self.area[0] / w, self.area[1] / h)
        self.stage.width, self.stage.height = w * scale, h * scale

    def resized(self, e):
        self.area = (e.width, e.height)
        self.layout()
        self.page.update()

    def notify(self, message):
        self.page.show_dialog(ft.SnackBar(message))

    async def work(self, func, *args):
        """Run func off the UI loop with controls locked. Returns None on failure."""
        self.busy = True
        self.refresh()
        try:
            return await asyncio.to_thread(func, *args)
        except Exception as ex:
            self.notify(f"Lỗi: {ex}")
            return None
        finally:
            self.busy = False

    # ---- selecting ----
    @property
    def mode(self):
        return next(iter(self.tool.selected))  # Flet returns a set, which has no [0]

    def drag_start(self, e):
        self.points = [] if self.busy else [(e.local_position.x, e.local_position.y)]

    def drag_move(self, e):
        if not self.points or self.busy:
            return
        self.points.append((e.local_position.x, e.local_position.y))
        (x0, y0), (x1, y1) = self.points[0], self.points[-1]
        if self.mode == "box":
            self.canvas.shapes = [cv.Rect(
                min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0),
                paint=ft.Paint(color=ft.Colors.RED, stroke_width=2, style=ft.PaintingStyle.STROKE),
            )]
        else:
            color = ft.Colors.RED if self.mode == "brush" else ft.Colors.WHITE
            self.canvas.shapes = [cv.Path(
                [cv.Path.MoveTo(x0, y0), *(cv.Path.LineTo(x, y) for x, y in self.points[1:])],
                paint=ft.Paint(
                    color=ft.Colors.with_opacity(0.5, color), stroke_width=self.size.value,
                    style=ft.PaintingStyle.STROKE, stroke_cap=ft.StrokeCap.ROUND, stroke_join=ft.StrokeJoin.ROUND,
                ),
            )]
        self.canvas.update()

    async def drag_end(self, e):
        points, self.points = self.points, []
        if not points or self.busy:
            return
        scale = self.image.shape[1] / self.stage.width
        pts = np.array(points) * scale
        if self.mode == "box":
            if np.abs(pts[-1] - pts[0]).min() >= 5:
                found = await self.work(inpaint.select_box, self.image, *pts[0], *pts[-1])
                if found is not None:
                    self.mask |= found
        else:
            stroke = np.zeros(self.mask.shape, np.uint8)
            line = np.rint(pts).astype(np.int32)
            width = max(1, round(self.size.value * scale))
            cv2.polylines(stroke, [line.reshape(-1, 1, 2)], False, 1, width)
            for p in (line[0], line[-1]):
                cv2.circle(stroke, (int(p[0]), int(p[1])), width // 2, 1, -1)
            if self.mode == "brush":
                self.mask |= stroke.astype(bool)
            else:
                self.mask &= ~stroke.astype(bool)
        self.show_mask()
        self.refresh()

    def clear(self, e):
        self.mask[:] = False
        self.show_mask()
        self.refresh()

    # ---- actions ----
    def load(self, data, name):
        with Image.open(io.BytesIO(data)) as im:
            self.image = np.array(ImageOps.exif_transpose(im).convert("RGB"))
        self.name = name
        self.mask = np.zeros(self.image.shape[:2], bool)
        self.history.clear()
        self.set_fill(0)
        self.stage.visible, self.hint.visible = True, False
        self.show_photo()
        self.layout()

    async def open(self, e):
        if self.busy or self.picking:
            return
        self.picking = True  # a double click must not open two dialogs
        try:
            files = await self.picker.pick_files(
                dialog_title="Chọn ảnh", with_data=True, file_type=ft.FilePickerFileType.CUSTOM,
                allowed_extensions=["jpg", "jpeg", "png", "webp", "bmp"],
            )
        finally:
            self.picking = False
        if not files:
            return
        try:
            self.load(files[0].bytes, files[0].name)
        except Exception as ex:
            self.notify(f"Không mở được “{files[0].name}”: {ex}")
        self.refresh()

    async def area_click(self, e):
        if self.image is None:  # with a picture open, clicks belong to the tools
            await self.open(e)

    def on_step(self, i, n):
        self.step = i, n, time.monotonic()

    async def tick(self):
        """Creep towards the end of the current region: LaMa itself reports no progress."""
        while True:
            i, n, start = self.step
            within = 0.95 * (1 - math.exp((start - time.monotonic()) / 4))
            self.set_fill(max(self.fill, (i + within) / n))
            self.save_box.update()
            await asyncio.sleep(0.1)

    async def remove(self, e):
        if not inpaint.MODEL_PATH.exists():
            self.notify("Đang tải model LaMa lần đầu (~206 MB)…")
        self.set_fill(0)
        self.on_step(0, 1)
        ticker = asyncio.create_task(self.tick())
        try:
            result = await self.work(inpaint.remove, self.image, self.mask, self.on_step)
        finally:
            ticker.cancel()
        self.set_fill(0 if result is None else 1)
        if result is not None:
            self.history.append(self.image)
            self.image = result
            self.mask[:] = False
            self.show_photo()
        self.refresh()

    def undo(self, e):
        self.image = self.history.pop()
        self.set_fill(0)
        self.mask[:] = False
        self.show_photo()
        self.refresh()

    async def save(self, e):
        data = await self.work(encode, self.image, "PNG")
        if data is not None:
            try:
                await self.picker.save_file(
                    dialog_title="Lưu ảnh", file_name=f"{Path(self.name).stem}_removed.png",
                    file_type=ft.FilePickerFileType.CUSTOM, allowed_extensions=["png"], src_bytes=data,
                )
            except Exception as ex:
                self.notify(f"Không lưu được: {ex}")
        self.refresh()


def main(page: ft.Page):
    page.title = "Remove Object"
    page.theme_mode = ft.ThemeMode.DARK  # light text and icons on the dark background
    page.bgcolor = "#222222"
    page.dark_theme = ft.Theme(color_scheme=ft.ColorScheme(
        primary=ORANGE, on_primary="#FFFFFF",
        secondary_container=ORANGE, on_secondary_container="#FFFFFF",  # selected tool
    ))
    Editor(page)


if __name__ == "__main__":
    ft.run(main)
