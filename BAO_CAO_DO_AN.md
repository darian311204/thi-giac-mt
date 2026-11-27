# BÁO CÁO ĐỒ ÁN MÔN HỌC: THỊ GIÁC MÁY TÍNH
**Đề tài:** Xây dựng Web App nhận diện ngôn ngữ ký hiệu qua Camera

---

## 1. Giới thiệu đề tài & Phân công công việc

### 1.1. Lý do chọn đề tài
Người khiếm thính gặp nhiều khó khăn khi giao tiếp với những người không biết ngôn ngữ ký hiệu. Vì vậy, nhóm em chọn đề tài **"Xây dựng Web App nhận diện ngôn ngữ ký hiệu qua Camera"** để ứng dụng kiến thức môn Thị giác máy tính vào thực tế. Ứng dụng giúp nhận diện các cử chỉ tay giao tiếp thông dụng qua webcam (hoặc ảnh/video tải lên), chuyển thành chữ viết và đọc thành tiếng.

### 1.2. Mục tiêu của nhóm
- Nhận diện được **100 cử chỉ ngôn ngữ ký hiệu thông dụng** (gồm **79 ký hiệu 1 bàn tay** và **21 ký hiệu kết hợp 2 bàn tay**) chia thành **10 nhóm chủ đề** (*Chào hỏi, Phản hồi, Giao tiếp, Cảm xúc, Sinh hoạt, Khẩn cấp, Phương hướng, Xã hội, Hoạt động, Số & Thời gian*).
- Cho phép người dùng **tự dạy thêm ký hiệu mới** và lưu vào database.
- Ghép các từ nhận diện được thành câu và **đọc phát âm (Tiếng Việt / Tiếng Anh)**.
- Hỗ trợ đầu vào linh hoạt (Webcam, tải ảnh/video, kéo thả, dán ảnh `Ctrl+V`), **chụp ảnh màn hình (Screenshot)** kết quả và bộ **kiểm thử tự động 100 ký hiệu không cần webcam (`test_no_cam.py`)**.

### 1.3. Phân công công việc (Nhóm 3 người)

| Thành viên | Phần phụ trách | File code chính | Công việc cụ thể |
| :--- | :--- | :--- | :--- |
| **Thành viên 1** | **Phần Python (Xử lý ảnh & Nhận diện)** | [sign_detector.py](file:///d:/Study/thi-giac-mt/sign_detector.py)<br>[test_no_cam.py](file:///d:/Study/thi-giac-mt/test_no_cam.py) | Dùng OpenCV và MediaPipe lấy 21 điểm mốc trên tối đa 2 bàn tay, tính góc khớp ngón tay, độ xòe/khép, khoảng cách chụm và 4 hướng bàn tay để phân loại **100 ký hiệu** (1 & 2 tay) và viết bộ kiểm thử tự động 100/100 ký hiệu. |
| **Thành viên 2** | **Phần API & Database (Backend)** | [main.py](file:///d:/Study/thi-giac-mt/main.py)<br>[gestures.db](file:///d:/Study/thi-giac-mt/gestures.db) | Viết server bằng FastAPI, tạo kết nối WebSocket để nhận ảnh liên tục từ web gửi về, viết các API lưu lịch sử, thêm/xóa ký hiệu mới vào SQLite và lưu ảnh chụp màn hình. |
| **Thành viên 3** | **Phần Web App (Frontend)** | [App.tsx](file:///d:/Study/thi-giac-mt/thigiacmt/src/App.tsx)<br>[App.css](file:///d:/Study/thi-giac-mt/thigiacmt/src/App.css) | Làm giao diện 100vh gọn gàng bằng React + TypeScript, bật webcam, vẽ khung xương bàn tay lên `<canvas>`, ghép từ thành câu, đọc giọng nói và xây dựng Từ điển 100 ký hiệu có tìm kiếm & lọc 1/2 tay. |

---

## 2. Sơ đồ hoạt động của hệ thống

Luồng chạy của chương trình gồm 3 bước chính:

```mermaid
flowchart LR
    A["1. Web App (React)\nLấy ảnh từ Webcam / Ảnh tải lên"] -->|"Gửi qua WebSocket\nhoặc API"| B["2. Backend (FastAPI)\nNhận ảnh & gọi hàm xử lý"]
    B --> C["3. Xử lý ảnh (Python + MediaPipe)\nTìm 21 điểm (tối đa 2 tay) & phân loại 100 ký hiệu"]
    C -->|"Trả kết quả JSON"| B
    B -->|"Trả về tên ký hiệu\n+ tọa độ 21 điểm"| A
```

---

## 3. Nội dung chi tiết từng phần

### Phần 1: Xử lý ảnh và Nhận diện 100 ký hiệu bằng Python (Thành viên 1)
- **Công cụ sử dụng:** Thư viện `opencv-python`, `mediapipe` (bản Tasks Vision với model [hand_landmarker.task](file:///d:/Study/thi-giac-mt/models/hand_landmarker.task)), `numpy`.
- **Các bước xử lý trong [sign_detector.py](file:///d:/Study/thi-giac-mt/sign_detector.py):**
  1. **Đọc ảnh và đổi hệ màu:** Ảnh gửi từ web về được OpenCV đọc ra hệ màu `BGR`, sau đó đổi sang `RGB` bằng `cv2.cvtColor()` để đưa vào MediaPipe.
  2. **Lấy 21 điểm trên bàn tay:** MediaPipe trả về tọa độ $(x, y, z)$ của 21 khớp tay (từ cổ tay điểm số `0` đến các đầu ngón tay điểm `4, 8, 12, 16, 20`), nhận diện tối đa **2 bàn tay cùng lúc** (`num_hands=2`).
  3. **Kiểm tra trạng thái ngón tay & hình học bàn tay (`analyze_fingers`):**
     - Tính **khoảng cách chuẩn hóa từ đầu ngón tay đến cổ tay** theo độ rộng lòng bàn tay kết hợp **góc khớp PIP 3D**.
     - Nếu góc khớp $> 130^\circ$ và đầu ngón tay vươn xa cổ tay hơn khớp giữa thì ngón đang **Duỗi**; góc trong khoảng $75^\circ - 128^\circ$ dùng để phân biệt các dáng **uốn cong** (chữ C, chữ O, móc chữ X, chữ E, vuốt Claw-5).
     - Xác định **4 hướng bàn tay** (*hướng lên, hướng xuống, ngang trái, ngang phải*), **độ xòe/khép** và **khoảng cách chụm đầu ngón (pinch)** giữa ngón cái với 4 ngón còn lại.
  4. **Nhận diện 100 ký hiệu thuộc 10 nhóm chủ đề (`classify_single_hand` & `_resolve_final_sign`):**
     - **79 ký hiệu 1 bàn tay** phân loại theo tổ hợp 32 bitmask 5 ngón, dáng chụm/cong đặc biệt và 4 hướng bàn tay; kết hợp **21 ký hiệu 2 bàn tay** (`TWO_HAND_COMBINATIONS`):
       - **Chào hỏi (10):** `Xin chào`, `Cảm ơn`, `Tạm biệt`, `Xin lỗi`, `Làm ơn`, `Chào mừng`, `Chúc mừng (2T)`, `Rất vui được gặp bạn (2T)`, `Hẹn gặp lại (2T)`, `Xin phép / Thứ lỗi (2T)`.
       - **Phản hồi (10):** `Đồng ý`, `Không đồng ý`, `OK`, `Đúng rồi`, `Sai rồi`, `Có thể`, `Xong rồi`, `Một chút`, `Đợi một chút`, `Thêm nữa`.
       - **Giao tiếp (10):** `Tôi / Số 1`, `Bạn`, `Gọi cho tôi`, `Câu hỏi`, `Hiểu rồi`, `Không hiểu`, `Tên`, `Nhìn / Xem`, `Bí mật`, `Điện thoại`.
       - **Cảm xúc (10):** `Tôi yêu bạn`, `Vui vẻ`, `Buồn bã`, `Chúc may mắn`, `Tuyệt vời`, `Bình tĩnh`, `Mạnh mẽ`, `Ngại ngùng`, `Giận dữ`, `Tự do`.
       - **Sinh hoạt (10):** `Ăn cơm`, `Uống nước`, `Tiền`, `Nhà`, `Nhà vệ sinh`, `Đi ngủ`, `Nước lọc`, `Cần / Muốn`, `Cà phê / Trà`, `Nấu ăn`.
       - **Khẩn cấp (10):** `Cần giúp đỡ`, `Dừng lại`, `Bác sĩ`, `Bị đau`, `Mệt mỏi`, `Thuốc`, `Bị sốt`, `Nguy hiểm`, `Cấp cứu khẩn cấp (2T)`, `Gọi xe cấp cứu (2T)`.
       - **Phương hướng (10):** `Rẽ trái`, `Rẽ phải`, `Tiến lên`, `Quay lại`, `Ở đây`, `Đằng kia`, `Đi xuống`, `Đi bộ`, `Đứng lên`, `Ngồi xuống`.
       - **Xã hội (10 — 2 tay):** `Gia đình`, `Bạn bè`, `Yêu thương`, `Hứa / Cam kết`, `Đồng thuận`, `Phản đối mạnh`, `Tập thể`, `Liên hoan`, `Bữa tiệc`, `Liên lạc`.
       - **Hoạt động (10):** `Đọc sách`, `Viết`, `Âm nhạc`, `Chơi`, `Máy bay / Du lịch`, `Xe cộ`, `Làm việc (2T)`, `Học tập (2T)`, `Chụp ảnh (2T)`, `Mua sắm (2T)`.
       - **Số & Thời gian (10):** `Số 0`, `Số 3`, `Số 4`, `Số 6`, `Số 7`, `Số 8`, `Số 9`, `Số 10 (2T)`, `Hôm qua / Trước đây`, `Ngày mai / Tiếp theo`.
  5. **Học ký hiệu mới:** Khi người dùng tự tạo ký hiệu mới, hệ thống chuẩn hóa 21 điểm về gốc cổ tay thành vector 42 chiều lưu vào SQLite. Khi nhận diện, tính khoảng cách Euclidean với mẫu đã lưu, nếu sai số nhỏ ($< 0.22$) thì nhận diện là ký hiệu tùy chỉnh đó.

---

### Phần 2: Xây dựng API Backend và Database (Thành viên 2)
- **Công cụ sử dụng:** `FastAPI`, `Uvicorn`, `WebSocket`, `SQLite3`.
- **Các công việc đã làm trong [main.py](file:///d:/Study/thi-giac-mt/main.py):**
  1. **Truyền nhận thời gian thực bằng WebSocket (`/ws/detect`):**
     - Duy trì kết nối liên tục giữa React và Python để xử lý khung hình Webcam khoảng 10 FPS với độ trễ `15 - 24ms`.
  2. **Các API REST phụ trợ:**
     - `GET /api/signs`: Lấy danh sách toàn bộ ký hiệu (gồm **100 ký hiệu tích hợp sẵn** + ký hiệu người dùng tự thêm).
     - `POST /api/detect`: Nhận diện từ 1 bức ảnh tải lên hoặc dán từ clipboard (`Ctrl+V`).
     - `POST /api/detect-landmarks`: Nhận trực tiếp tọa độ 21 điểm (1 hoặc 2 bàn tay) phục vụ kiểm thử.
     - `POST /api/custom-signs` & `DELETE /api/custom-signs/{id}`: Lưu hoặc xóa ký hiệu tự dạy.
     - `GET / POST / DELETE /api/history`: Xem, lưu và xóa lịch sử nhận diện.
     - `GET / POST / DELETE /api/screenshots`: Nhận ảnh chụp màn hình từ Web gửi lên và lưu thành file `.png` trong `screenshots/`.
  3. **Thiết kế Database SQLite ([gestures.db](file:///d:/Study/thi-giac-mt/gestures.db)):**
     - Bảng `custom_signs`: Lưu thông tin ký hiệu tự thêm (`id`, `label_vi`, `label_en`, `emoji`, `how_to`, `feature_vector`).
     - Bảng `detection_history`: Lưu lịch sử nhận diện (`id`, `sign_id`, `label_vi`, `confidence`, `created_at`).

---

### Phần 3: Giao diện Web App bằng React + TypeScript (Thành viên 3)
- **Công cụ sử dụng:** `React`, `TypeScript`, `Vite`, `HTML5 Canvas`, `Web Speech API`.
- **Các chức năng đã làm trong [App.tsx](file:///d:/Study/thi-giac-mt/thigiacmt/src/App.tsx):**
  1. **Màn hình Camera gọn 100vh và vẽ khung xương 21 điểm (tối đa 2 tay):**
     - Dùng `navigator.mediaDevices.getUserMedia` để bật webcam và đặt `<canvas>` đè lên `<video>`, vẽ khung xương, khung bao và nhãn `Tay Trái / Tay Phải` cho cả 1 và 2 bàn tay.
  2. **Ghép từ thành câu và đọc giọng nói (Text-to-Speech):**
     - Cơ chế **giữ tay ổn định khoảng 0.85 giây** (có thanh tiến trình 100%) mới chốt từ vào ô **Ghép câu** để tránh nhận diện nhầm khi chuyển dáng tay.
     - Tích hợp `window.speechSynthesis` đọc phát âm Tiếng Việt (`vi-VN`) và Tiếng Anh (`en-US`).
  3. **Tải ảnh/video, Dán ảnh (`Ctrl+V`) & Chụp Screenshot:**
     - Hỗ trợ tải ảnh/video từ máy, kéo thả vào khung hình hoặc bấm `Ctrl + V` để dán ảnh kiểm tra trực tiếp.
     - **Chụp Screenshot:** Ghép hình ảnh hiện tại + khung xương + tên ký hiệu + thời gian thành 1 tấm ảnh `.png` lưu vào thư mục `screenshots/`.
  4. **Trang Từ điển 100 ký hiệu & Trang Tự dạy ký hiệu mới:**
     - Hiển thị đầy đủ **100 ký hiệu** chia theo **10 nhóm chủ đề**, tích hợp ô **tìm kiếm nhanh**, bộ lọc **1 tay / 2 tay**, nhãn hướng dẫn cách thực hiện và form lưu ký hiệu tùy chỉnh vào SQLite.

---

## 4. Kết quả đạt được & Hướng phát triển

### 4.1. Kết quả chạy thử nghiệm
- Nhóm đã chạy kiểm thử toàn bộ bằng [test_no_cam.py](file:///d:/Study/thi-giac-mt/test_no_cam.py) và kiểm tra thực tế trên giao diện Web:
  - Nhận diện chính xác **100/100 ký hiệu** (79 ký hiệu 1 tay + 21 ký hiệu 2 tay, đạt **100.0%**) với độ tin cậy từ **91% – 98%**.
  - Tốc độ xử lý mỗi khung hình nhanh (khoảng **15 – 25ms**), hiển thị mượt mà trên giao diện 100vh.
  - Các chức năng tìm kiếm từ điển 100 ký hiệu, ghép câu, đọc phát âm Tiếng Việt/Anh, lưu lịch sử SQLite và chụp ảnh màn hình hoạt động ổn định.

### 4.2. Hạn chế & Hướng phát triển
- **Hạn chế:** Hiện tại hệ thống nhận diện các **ký hiệu tĩnh** (1 tay và 2 tay tại một thời điểm), chưa nhận diện được các cử chỉ yêu cầu quỹ đạo chuyển động liên tục theo thời gian.
- **Hướng phát triển:** Thu thập thêm dữ liệu chuỗi thời gian và áp dụng mô hình học sâu (như LSTM / Transformer trên chuỗi landmarks) để nhận diện các câu ký hiệu động phức tạp hơn.
