# SignVision AI — Hệ thống Nhận diện 100 Ngôn ngữ Ký hiệu qua Camera

Ứng dụng Web thời gian thực nhận diện **100 Ngôn ngữ Ký hiệu Giao tiếp Thông dụng (1 & 2 bàn tay)** sử dụng **React + TypeScript (Vite)** kết nối với **Python Backend (FastAPI + OpenCV + MediaPipe HandLandmarker 21 3D Points)**.

Dự án tích hợp sẵn **Bộ Công cụ Kiểm thử Không Cần Camera (`test_no_cam.py`)** kiểm thử toàn bộ 100 ký hiệu và tính năng **Chụp màn hình kết quả (Screenshot)** trực tiếp trên giao diện.

---

## ✨ Tính năng Chính

1. **Nhận diện 100 Ngôn ngữ Ký hiệu Giao tiếp Thông dụng (Chia theo 10 nhóm chủ đề: 79 ký hiệu 1 bàn tay + 21 ký hiệu 2 bàn tay) + Ký hiệu Tùy chỉnh**:
   - **1. Chào hỏi (10):** `👋 Xin chào`, `🙏 Cảm ơn`, `✌️ Tạm biệt / Hòa bình`, `✊ Xin lỗi`, `🫳 Làm ơn`, `🤝 Chào mừng`, `👏 Chúc mừng (2 tay)`, `🤗 Rất vui được gặp bạn (2 tay)`, `🙌 Hẹn gặp lại (2 tay)`, `🙇 Xin phép / Thứ lỗi (2 tay)`.
   - **2. Phản hồi (10):** `👍 Đồng ý / Tốt`, `👎 Không đồng ý`, `👌 OK / Ổn`, `✅ Đúng rồi`, `❌ Sai rồi`, `🤔 Có thể`, `🏁 Xong rồi`, `🤏 Một chút / Nhỏ bé`, `⏳ Đợi một chút`, `➕ Thêm nữa`.
   - **3. Giao tiếp (10):** `☝️ Tôi / Số 1 / Chú ý`, `👉 Bạn`, `🤙 Gọi cho tôi`, `❓ Câu hỏi / Tại sao`, `💡 Hiểu rồi`, `🤷 Không hiểu`, `🏷️ Tên / Giới thiệu`, `👀 Nhìn / Xem`, `🔒 Bí mật`, `📞 Điện thoại / Nhắn tin`.
   - **4. Cảm xúc (10):** `🤟 Tôi yêu bạn`, `😊 Vui vẻ / Hạnh phúc`, `😢 Buồn bã`, `🤞 Chúc may mắn`, `🤘 Tuyệt vời`, `🧘 Bình tĩnh`, `💪 Mạnh mẽ / Cố lên`, `😳 Ngại ngùng`, `😠 Giận dữ`, `🕊️ Tự do / Hào hứng`.
   - **5. Sinh hoạt (10):** `🍚 Ăn cơm / Đói bụng`, `🥤 Uống nước / Khát`, `💰 Tiền / Thanh toán`, `🏠 Nhà / Về nhà`, `🚻 Nhà vệ sinh`, `😴 Đi ngủ / Nghỉ ngơi`, `💧 Nước lọc`, `🪝 Cần / Muốn`, `☕ Cà phê / Trà`, `🍳 Nấu ăn`.
   - **6. Khẩn cấp (10):** `🆘 Cần giúp đỡ`, `✋ Dừng lại`, `🏥 Bác sĩ / Bệnh viện`, `🤕 Bị đau`, `😫 Mệt mỏi`, `💊 Thuốc`, `🤒 Bị sốt`, `⚠️ Nguy hiểm`, `🚨 Cấp cứu khẩn cấp (2 tay)`, `🚑 Gọi xe cấp cứu (2 tay)`.
   - **7. Phương hướng (10):** `⬅️ Rẽ trái`, `➡️ Rẽ phải`, `⬆️ Tiến lên`, `↩️ Quay lại`, `📌 Ở đây`, `📍 Đằng kia`, `⬇️ Đi xuống`, `🚶 Đi bộ`, `🧍 Đứng lên`, `🪑 Ngồi xuống`.
   - **8. Xã hội (10 — 2 bàn tay):** `👨‍👩‍👧‍👦 Gia đình`, `🫂 Bạn bè`, `❤️ Yêu thương`, `🤝 Hứa / Cam kết`, `👍 Đồng thuận / Hợp tác`, `🙅 Phản đối mạnh`, `👥 Tập thể / Đồng đội`, `🍻 Liên hoan / Chúc mừng`, `🍽️ Bữa tiệc / Ăn chung`, `📲 Liên lạc / Kết nối`.
   - **9. Hoạt động (10):** `📖 Đọc sách`, `✍️ Viết`, `🎵 Âm nhạc`, `🎮 Chơi / Giải trí`, `✈️ Máy bay / Du lịch`, `🚗 Xe cộ`, `💼 Làm việc (2 tay)`, `🎓 Học tập / Trường học (2 tay)`, `📷 Chụp ảnh (2 tay)`, `🛍️ Mua sắm (2 tay)`.
   - **10. Số & Thời gian (10):** `0️⃣ Số 0`, `3️⃣ Số 3`, `4️⃣ Số 4`, `6️⃣ Số 6`, `7️⃣ Số 7`, `8️⃣ Số 8`, `9️⃣ Số 9`, `🔟 Số 10 (2 tay)`, `⏪ Hôm qua / Trước đây`, `⏩ Ngày mai / Tiếp theo`.
2. **Hỗ trợ Đa nguồn Đầu vào & Kiểm thử Khi Chưa Có Webcam**:
   - **🎥 Webcam thời gian thực (WebSocket)**: Truyền nhận liên tục qua `/ws/detect` với khung xương 21 điểm 3D cho tối đa 2 bàn tay.
   - **📁 Tải Ảnh / Video hoặc Dán Ảnh (`Ctrl + V`)**: Tải file ảnh/video từ máy tính, kéo thả hoặc dán trực tiếp ảnh chụp màn hình (`Ctrl + V`) để MediaPipe phân tích.
   - **🧪 Kịch bản Kiểm thử CLI (`test_no_cam.py`)**: Kiểm tra tự động **100/100 ký hiệu** (79 một tay + 21 hai tay) qua dòng lệnh.
3. **📖 Từ điển Ký hiệu Thông minh**:
   - Tìm kiếm nhanh theo tên Việt/Anh/cách thực hiện, lọc theo **10 nhóm chủ đề** và lọc theo số lượng bàn tay (**1 tay / 2 tay**).
4. **📸 Chụp Ảnh Màn hình Kết quả (Screenshot Gallery)**:
   - Chụp và ghép khung hình hiện tại + khung xương 21 điểm + hộp thông tin nhận diện + nhãn thời gian thành file `.png` lưu vào thư mục `screenshots/` và hiển thị ngay trên Web.
5. **💬 Ghép câu Giao tiếp & Phát âm (Text-to-Speech)**:
   - Tự động ghép các ký hiệu thành câu hoàn chỉnh và phát âm tiếng Việt (`vi-VN`) hoặc tiếng Anh (`en-US`).
6. **✨ Tự huấn luyện Ký hiệu mới (Custom Sign Trainer - SQLite)**:
   - Chụp mẫu vector 21 điểm mốc chuẩn hóa và lưu ký hiệu mới vào cơ sở dữ liệu `gestures.db`.

---

## 🛠️ Cài đặt trên Môi trường Mới Hoàn toàn

### Yêu cầu hệ thống cần cài trước (Prerequisites)
1. **Python 3.10 – 3.13**: Tải tại [python.org](https://www.python.org/downloads/) *(lưu ý tích chọn **"Add python.exe to PATH"** khi cài trên Windows)*.
2. **Node.js (v18 trở lên, khuyến nghị LTS v20/v22)**: Tải tại [nodejs.org](https://nodejs.org/) *(đi kèm `npm`)*.
3. **Git**: Tải tại [git-scm.com](https://git-scm.com/).

---

### Các bước thiết lập & chạy dự án từ đầu

#### Bước 1: Clone dự án về máy
```powershell
git clone https://github.com/darian311204/thi-giac-mt.git
cd thi-giac-mt
```

#### Bước 2: Tạo môi trường ảo Python & cài đặt thư viện Backend
```powershell
# Tạo virtualenv
python -m venv venv

# Kích hoạt virtualenv (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Cài đặt toàn bộ thư viện Python từ requirements.txt
pip install -r requirements.txt
```
*(Nếu không dùng `requirements.txt`, có thể chạy trực tiếp: `pip install fastapi "uvicorn[standard]" python-multipart mediapipe opencv-python numpy pillow`)*

#### Bước 3: Khởi chạy Python Backend (Terminal 1)
```powershell
.\venv\Scripts\python.exe main.py
```
- Backend sẽ tự động kiểm tra mô hình `models/hand_landmarker.task` (tự tải nếu chưa có) và chạy tại: `http://127.0.0.1:8008`

#### Bước 4: Cài đặt & khởi chạy React Frontend (Mở Terminal 2)
```powershell
cd thigiacmt
npm install
npm run dev
```
- Mở trình duyệt truy cập: `http://localhost:5173`

#### Bước 5 (Tùy chọn): Kiểm thử nhanh 100 ký hiệu bằng dòng lệnh không cần Camera
```powershell
.\venv\Scripts\python.exe test_no_cam.py
```
