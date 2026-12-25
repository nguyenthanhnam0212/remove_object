# Remove Object

Ứng dụng desktop xóa vật thể khỏi ảnh. Bạn đánh dấu vật thể, ứng dụng xóa nó và vẽ lại phần nền bằng model AI [LaMa](https://github.com/advimman/lama). Ảnh được xử lý ngay trên máy bằng CPU.

Giao diện viết bằng [Flet](https://flet.dev), nền tảng đích là Windows.

## Chức năng

- Mở ảnh JPG, JPEG, PNG, WebP, BMP; tự xoay ảnh theo thông tin EXIF.
- Chọn vùng cần xóa bằng ba công cụ:
  - **Cọ** (mặc định): tô lên vật thể.
  - **Tẩy**: bỏ bớt phần đã tô.
  - **Khoanh vùng**: kéo một khung quanh vật thể, ứng dụng tự tách vật thể trong khung (GrabCut). Nếu không tách được, cả khung được chọn.
- Xóa nhiều vùng trong một lần; nút **Lưu ảnh** hiển thị tiến độ ước lượng.
- Hoàn tác tối đa 10 lần xóa gần nhất.
- Lưu kết quả thành PNG ở kích thước ảnh gốc.

## Cài đặt

Yêu cầu Python 3.10 trở lên.

```bash
python -m pip install -r requirements.txt
```

Lần đầu bấm **Xóa vật thể**, ứng dụng tải model LaMa (khoảng 206 MB) về `~/.cache/remove-object/big-lama.pt`. Lần đó cần có mạng; các lần sau dùng lại file đã tải.

## Chạy ứng dụng

Chạy tại thư mục gốc của dự án:

```bash
flet run
```

Nếu terminal báo không tìm thấy lệnh `flet`:

```bash
python -m flet_cli.cli run
```

## Cách dùng

1. Bấm **Chọn ảnh** hoặc bấm vào vùng trống ở giữa.
2. Đánh dấu vật thể bằng **Cọ** hoặc **Khoanh vùng**. Chỉnh nét bằng thanh **Cỡ cọ / tẩy**. Vùng đã chọn có màu đỏ.
3. Sửa vùng chọn bằng **Tẩy**, hoặc bấm **Bỏ chọn** để làm lại.
4. Bấm **Xóa vật thể** và chờ nút **Lưu ảnh** được tô đầy màu cam.
5. Bấm **Lưu ảnh**. Tên file mặc định là `<tên ảnh gốc>_removed.png`.

## Đóng gói cho Windows

```bash
python -m pip install pyinstaller
python -m flet_cli.cli pack src/main.py -n RemoveObject -i src/assets/icon.ico -y
```

Kết quả là một file duy nhất `dist/RemoveObject.exe` (khoảng 320 MB), chạy được mà không cần cài Python. Mỗi lần mở, file này phải tự giải nén nên mất hơn 10 giây. Thêm `-D` để đóng gói thành thư mục (khoảng 760 MB): mở nhanh hơn, nhưng phải sao chép cả thư mục.

File exe không kèm model LaMa; máy mới cần có mạng ở lần xóa đầu tiên.

## Kiểm thử

```bash
python -m pip install "flet[test]>=1.2.0"
python -m pytest
```

`tests/test_main.py` khởi động ứng dụng qua Flutter nên cần Flutter SDK và Developer Mode, đồng thời tạo thư mục `build/`. Hai file test còn lại không cần. `tests/test_inpaint.py` có thể tải model nếu máy chưa có.

## Cấu trúc mã nguồn

| File | Vai trò |
| --- | --- |
| `src/main.py` | Giao diện, công cụ chọn vùng, hoàn tác, mở và lưu ảnh |
| `src/inpaint.py` | Tải model, tách vật thể (GrabCut), xóa từng vùng |
| `src/lama.py` | Mạng LaMa viết bằng PyTorch và phần đọc trọng số |
| `tests/` | Kiểm thử tự động |

## Giới hạn

- Vật thể có cạnh dài trên 512 px được xử lý ở độ phân giải thấp hơn rồi phóng lại, nên phần nền vẽ lại có thể hơi mờ. Tăng `MAX_INPUT` trong `src/inpaint.py` để nét hơn; đổi lại, ứng dụng chạy chậm hơn và tốn RAM hơn.
