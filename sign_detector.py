import os
import math
import time
import json
import sqlite3
import urllib.request
from typing import Dict, List, Optional, Tuple, Any
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
DB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gestures.db")

# Standard 21 hand landmark connections for skeleton drawing
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)  # Pinky & Palm
]

# Built-in Sign Language Dictionary (100 Common Sign Language Gestures across 10 Categories)
SIGN_DICTIONARY: Dict[str, Dict[str, Any]] = {
    # =========================================================================
    # 1. Nhóm Chào hỏi (10)
    # =========================================================================
    "hello": {
        "id": "hello",
        "label_vi": "Xin chào",
        "label_en": "Hello",
        "emoji": "👋",
        "category": "Chào hỏi",
        "hands": 1,
        "how_to": "Giơ bàn tay mở rộng, xòe cả 5 ngón tay hướng lên trên.",
        "color": "#3b82f6",
    },
    "thank_you": {
        "id": "thank_you",
        "label_vi": "Cảm ơn",
        "label_en": "Thank You",
        "emoji": "🙏",
        "category": "Chào hỏi",
        "hands": 1,
        "how_to": "Duỗi thẳng 5 ngón tay hướng lên và khép sát 4 ngón chính vào nhau.",
        "color": "#10b981",
    },
    "peace": {
        "id": "peace",
        "label_vi": "Tạm biệt / Hòa bình",
        "label_en": "Peace / Goodbye",
        "emoji": "✌️",
        "category": "Chào hỏi",
        "hands": 1,
        "how_to": "Giơ ngón trỏ và ngón giữa tách hình chữ V hướng lên, gập 3 ngón còn lại.",
        "color": "#8b5cf6",
    },
    "sorry": {
        "id": "sorry",
        "label_vi": "Xin lỗi",
        "label_en": "Sorry",
        "emoji": "✊",
        "category": "Chào hỏi",
        "hands": 1,
        "how_to": "Nắm gọn cả 5 ngón tay thành nắm đấm thẳng đứng trước ngực.",
        "color": "#f59e0b",
    },
    "please": {
        "id": "please",
        "label_vi": "Làm ơn / Xin vui lòng",
        "label_en": "Please",
        "emoji": "🫳",
        "category": "Chào hỏi",
        "hands": 1,
        "how_to": "Mở cả 5 ngón tay và đặt bàn tay xoay ngang hướng sang trái trước ngực.",
        "color": "#06b6d4",
    },
    "welcome": {
        "id": "welcome",
        "label_vi": "Chào mừng / Mời vào",
        "label_en": "Welcome",
        "emoji": "🤝",
        "category": "Chào hỏi",
        "hands": 1,
        "how_to": "Mở cả 5 ngón tay và xoay bàn tay nằm ngang hướng sang phải như mời vào.",
        "color": "#14b8a6",
    },
    "congratulations": {
        "id": "congratulations",
        "label_vi": "Chúc mừng / Vỗ tay",
        "label_en": "Congratulations",
        "emoji": "👏",
        "category": "Chào hỏi",
        "hands": 2,
        "how_to": "Hai tay: Cả 2 bàn tay cùng duỗi thẳng 5 ngón khép sát (Cảm ơn + Cảm ơn).",
        "color": "#f59e0b",
    },
    "nice_to_meet": {
        "id": "nice_to_meet",
        "label_vi": "Rất vui được gặp bạn",
        "label_en": "Nice to Meet You",
        "emoji": "🤗",
        "category": "Chào hỏi",
        "hands": 2,
        "how_to": "Hai tay: 1 tay mở xòe Xin chào kết hợp 1 tay giơ chữ V (Xin chào + Hòa bình).",
        "color": "#3b82f6",
    },
    "see_you_again": {
        "id": "see_you_again",
        "label_vi": "Hẹn gặp lại",
        "label_en": "See You Again",
        "emoji": "🙌",
        "category": "Chào hỏi",
        "hands": 2,
        "how_to": "Hai tay: Giơ chữ V bằng cả hai bàn tay cùng lúc (Tạm biệt + Tạm biệt).",
        "color": "#8b5cf6",
    },
    "excuse_me": {
        "id": "excuse_me",
        "label_vi": "Xin phép / Thứ lỗi",
        "label_en": "Excuse Me",
        "emoji": "🙇",
        "category": "Chào hỏi",
        "hands": 2,
        "how_to": "Hai tay: 1 bàn tay mở ngang Làm ơn kết hợp 1 bàn tay khép thẳng Cảm ơn.",
        "color": "#06b6d4",
    },

    # =========================================================================
    # 2. Nhóm Phản hồi (10)
    # =========================================================================
    "yes_good": {
        "id": "yes_good",
        "label_vi": "Đồng ý / Tốt",
        "label_en": "Yes / Good",
        "emoji": "👍",
        "category": "Phản hồi",
        "hands": 1,
        "how_to": "Nắm 4 ngón tay lại và giơ ngón cái hướng thẳng lên trên.",
        "color": "#22c55e",
    },
    "no_bad": {
        "id": "no_bad",
        "label_vi": "Không đồng ý",
        "label_en": "No / Dislike",
        "emoji": "👎",
        "category": "Phản hồi",
        "hands": 1,
        "how_to": "Nắm 4 ngón tay lại và chúc ngón cái hướng thẳng xuống dưới.",
        "color": "#ef4444",
    },
    "ok": {
        "id": "ok",
        "label_vi": "OK / Ổn",
        "label_en": "OK / Fine",
        "emoji": "👌",
        "category": "Phản hồi",
        "hands": 1,
        "how_to": "Chạm đầu ngón cái và đầu ngón trỏ thành vòng tròn, duỗi thẳng 3 ngón còn lại.",
        "color": "#0ea5e9",
    },
    "correct": {
        "id": "correct",
        "label_vi": "Đúng rồi / Chính xác",
        "label_en": "Correct / Right",
        "emoji": "✅",
        "category": "Phản hồi",
        "hands": 1,
        "how_to": "Duỗi ngón cái và ngón trỏ tạo góc chữ L hướng lên, gập 3 ngón còn lại.",
        "color": "#10b981",
    },
    "wrong": {
        "id": "wrong",
        "label_vi": "Sai rồi / Không phải",
        "label_en": "Wrong / False",
        "emoji": "❌",
        "category": "Phản hồi",
        "hands": 1,
        "how_to": "Chỉ duỗi thẳng ngón út hướng lên, gập 4 ngón còn lại.",
        "color": "#f43f5e",
    },
    "maybe": {
        "id": "maybe",
        "label_vi": "Có thể / Chưa chắc",
        "label_en": "Maybe / Unsure",
        "emoji": "🤔",
        "category": "Phản hồi",
        "hands": 1,
        "how_to": "Duỗi ngón trỏ và ngón áp út, gập ngón cái, ngón giữa và ngón út.",
        "color": "#a855f7",
    },
    "finish": {
        "id": "finish",
        "label_vi": "Xong rồi / Kết thúc",
        "label_en": "Finish / Done",
        "emoji": "🏁",
        "category": "Phản hồi",
        "hands": 1,
        "how_to": "Nắm gọn cả 5 ngón tay thành nắm đấm và xoay cổ tay hướng chúc xuống dưới.",
        "color": "#22c55e",
    },
    "small": {
        "id": "small",
        "label_vi": "Một chút / Nhỏ bé",
        "label_en": "Small / A Little",
        "emoji": "🤏",
        "category": "Phản hồi",
        "hands": 1,
        "how_to": "Chụm sát đầu ngón cái và đầu ngón trỏ như kẹp vật nhỏ, gập chặt 3 ngón còn lại.",
        "color": "#38bdf8",
    },
    "wait": {
        "id": "wait",
        "label_vi": "Đợi một chút",
        "label_en": "Wait / Hold On",
        "emoji": "⏳",
        "category": "Phản hồi",
        "hands": 1,
        "how_to": "Duỗi 3 ngón trỏ, giữa, áp út và xoay bàn tay nằm ngang hướng sang trái.",
        "color": "#f59e0b",
    },
    "more": {
        "id": "more",
        "label_vi": "Thêm nữa",
        "label_en": "More",
        "emoji": "➕",
        "category": "Phản hồi",
        "hands": 1,
        "how_to": "Duỗi 3 ngón trỏ, giữa, áp út và xoay bàn tay nằm ngang hướng sang phải.",
        "color": "#10b981",
    },

    # =========================================================================
    # 3. Nhóm Giao tiếp (10)
    # =========================================================================
    "point_one": {
        "id": "point_one",
        "label_vi": "Tôi / Số 1 / Chú ý",
        "label_en": "Me / One / Attention",
        "emoji": "☝️",
        "category": "Giao tiếp",
        "hands": 1,
        "how_to": "Chỉ duỗi thẳng ngón trỏ hướng lên trên, gập 4 ngón còn lại.",
        "color": "#6366f1",
    },
    "you": {
        "id": "you",
        "label_vi": "Bạn / Người đối diện",
        "label_en": "You",
        "emoji": "👉",
        "category": "Giao tiếp",
        "hands": 1,
        "how_to": "Duỗi ngón trỏ hướng ngang sang trái về phía người đối diện, gập 4 ngón còn lại.",
        "color": "#3b82f6",
    },
    "call_me": {
        "id": "call_me",
        "label_vi": "Gọi cho tôi",
        "label_en": "Call Me",
        "emoji": "🤙",
        "category": "Giao tiếp",
        "hands": 1,
        "how_to": "Duỗi ngón cái và ngón út hướng lên, gập 3 ngón giữa vào lòng bàn tay.",
        "color": "#14b8a6",
    },
    "question": {
        "id": "question",
        "label_vi": "Câu hỏi / Tại sao?",
        "label_en": "Question / Why",
        "emoji": "❓",
        "category": "Giao tiếp",
        "hands": 1,
        "how_to": "Gập ngón cái và ngón trỏ vào trong, duỗi thẳng 3 ngón giữa, áp út và út.",
        "color": "#f97316",
    },
    "understand": {
        "id": "understand",
        "label_vi": "Hiểu rồi",
        "label_en": "Understand",
        "emoji": "💡",
        "category": "Giao tiếp",
        "hands": 1,
        "how_to": "Nắm 4 ngón tay thẳng đứng và mở ngón cái hướng ngang (tư thế chữ A).",
        "color": "#eab308",
    },
    "dont_understand": {
        "id": "dont_understand",
        "label_vi": "Không hiểu",
        "label_en": "Don't Understand",
        "emoji": "🤷",
        "category": "Giao tiếp",
        "hands": 1,
        "how_to": "Chỉ duỗi thẳng ngón giữa hướng lên, gập ngón cái, trỏ, áp út và út.",
        "color": "#64748b",
    },
    "name": {
        "id": "name",
        "label_vi": "Tên / Giới thiệu",
        "label_en": "Name",
        "emoji": "🏷️",
        "category": "Giao tiếp",
        "hands": 1,
        "how_to": "Duỗi thẳng ngón trỏ và ngón giữa khép sát song song vào nhau (ký hiệu chữ U).",
        "color": "#06b6d4",
    },
    "look": {
        "id": "look",
        "label_vi": "Nhìn / Xem",
        "label_en": "Look / See",
        "emoji": "👀",
        "category": "Giao tiếp",
        "hands": 1,
        "how_to": "Duỗi ngón trỏ và ngón giữa rồi xoay bàn tay nằm ngang hướng sang trái.",
        "color": "#38bdf8",
    },
    "secret": {
        "id": "secret",
        "label_vi": "Bí mật / Giữ kín",
        "label_en": "Secret / Lock",
        "emoji": "🔒",
        "category": "Giao tiếp",
        "hands": 1,
        "how_to": "Nắm chặt nắm đấm và xoay bàn tay nằm ngang hướng sang phải.",
        "color": "#8b5cf6",
    },
    "telephone": {
        "id": "telephone",
        "label_vi": "Điện thoại / Nhắn tin",
        "label_en": "Phone / Message",
        "emoji": "📞",
        "category": "Giao tiếp",
        "hands": 1,
        "how_to": "Duỗi ngón cái và ngón út (kiểu gọi điện) rồi xoay bàn tay nằm ngang hướng sang phải.",
        "color": "#0ea5e9",
    },

    # =========================================================================
    # 4. Nhóm Cảm xúc (10)
    # =========================================================================
    "i_love_you": {
        "id": "i_love_you",
        "label_vi": "Tôi yêu bạn",
        "label_en": "I Love You",
        "emoji": "🤟",
        "category": "Cảm xúc",
        "hands": 1,
        "how_to": "Duỗi thẳng ngón cái, ngón trỏ và ngón út hướng lên; gập ngón giữa và áp út.",
        "color": "#ec4899",
    },
    "happy": {
        "id": "happy",
        "label_vi": "Vui vẻ / Hạnh phúc",
        "label_en": "Happy",
        "emoji": "😊",
        "category": "Cảm xúc",
        "hands": 1,
        "how_to": "Duỗi ngón cái, ngón trỏ, ngón giữa và ngón út; chỉ gập ngón áp út.",
        "color": "#22c55e",
    },
    "sad": {
        "id": "sad",
        "label_vi": "Buồn bã",
        "label_en": "Sad",
        "emoji": "😢",
        "category": "Cảm xúc",
        "hands": 1,
        "how_to": "Duỗi 4 ngón chính hướng chúc xuống dưới, gập ngón cái vào lòng bàn tay.",
        "color": "#60a5fa",
    },
    "wish_luck": {
        "id": "wish_luck",
        "label_vi": "Chúc may mắn / Hy vọng",
        "label_en": "Good Luck / Hope",
        "emoji": "🤞",
        "category": "Cảm xúc",
        "hands": 1,
        "how_to": "Duỗi ngón trỏ và ngón giữa bắt chéo sát vào nhau (ký hiệu chữ R).",
        "color": "#10b981",
    },
    "awesome": {
        "id": "awesome",
        "label_vi": "Tuyệt vời / Xuất sắc",
        "label_en": "Awesome / Rock",
        "emoji": "🤘",
        "category": "Cảm xúc",
        "hands": 1,
        "how_to": "Duỗi thẳng ngón trỏ và ngón út hướng lên, gập ngón cái, giữa và áp út.",
        "color": "#f43f5e",
    },
    "calm_down": {
        "id": "calm_down",
        "label_vi": "Bình tĩnh / Thư giãn",
        "label_en": "Calm Down / Relax",
        "emoji": "🧘",
        "category": "Cảm xúc",
        "hands": 1,
        "how_to": "Mở xòe rộng cả 5 ngón tay và hướng lòng bàn tay chúc xuống dưới.",
        "color": "#14b8a6",
    },
    "strong": {
        "id": "strong",
        "label_vi": "Mạnh mẽ / Cố lên",
        "label_en": "Strong / Fighting",
        "emoji": "💪",
        "category": "Cảm xúc",
        "hands": 1,
        "how_to": "Nắm chặt nắm đấm và xoay cổ tay nằm ngang hướng sang trái.",
        "color": "#f97316",
    },
    "shy": {
        "id": "shy",
        "label_vi": "Ngại ngùng / Xấu hổ",
        "label_en": "Shy / Embarrassed",
        "emoji": "😳",
        "category": "Cảm xúc",
        "hands": 1,
        "how_to": "Co cong nhẹ 4 ngón tay thành hình chữ E, gập ngón cái vào lòng bàn tay.",
        "color": "#f472b6",
    },
    "angry": {
        "id": "angry",
        "label_vi": "Giận dữ / Bực bội",
        "label_en": "Angry / Frustrated",
        "emoji": "😠",
        "category": "Cảm xúc",
        "hands": 1,
        "how_to": "Mở ngón cái và co cong 4 ngón còn lại xòe rộng như móng vuốt (Claw-5).",
        "color": "#ef4444",
    },
    "freedom": {
        "id": "freedom",
        "label_vi": "Tự do / Hào hứng",
        "label_en": "Freedom / Excited",
        "emoji": "🕊️",
        "category": "Cảm xúc",
        "hands": 1,
        "how_to": "Giữ dáng tay I Love You (cái, trỏ, út) rồi xoay ngang bàn tay hướng sang trái.",
        "color": "#38bdf8",
    },

    # =========================================================================
    # 5. Nhóm Sinh hoạt (10)
    # =========================================================================
    "eat": {
        "id": "eat",
        "label_vi": "Ăn cơm / Đói bụng",
        "label_en": "Eat / Hungry",
        "emoji": "🍚",
        "category": "Sinh hoạt",
        "hands": 1,
        "how_to": "Chụm cả 5 đầu ngón tay chạm sát vào một điểm tạo hình búp tay.",
        "color": "#f59e0b",
    },
    "drink": {
        "id": "drink",
        "label_vi": "Uống nước / Khát",
        "label_en": "Drink / Thirsty",
        "emoji": "🥤",
        "category": "Sinh hoạt",
        "hands": 1,
        "how_to": "Khép 4 ngón tay uốn cong hình chữ C và mở ngón cái như đang cầm cốc.",
        "color": "#38bdf8",
    },
    "money": {
        "id": "money",
        "label_vi": "Tiền / Thanh toán",
        "label_en": "Money / Pay",
        "emoji": "💰",
        "category": "Sinh hoạt",
        "hands": 1,
        "how_to": "Duỗi ngón cái và ngón giữa, gập ngón trỏ, áp út và út.",
        "color": "#eab308",
    },
    "home": {
        "id": "home",
        "label_vi": "Nhà / Về nhà",
        "label_en": "Home",
        "emoji": "🏠",
        "category": "Sinh hoạt",
        "hands": 1,
        "how_to": "Duỗi ngón cái, ngón giữa và ngón áp út; gập ngón trỏ và ngón út.",
        "color": "#8b5cf6",
    },
    "restroom": {
        "id": "restroom",
        "label_vi": "Nhà vệ sinh",
        "label_en": "Restroom / Toilet",
        "emoji": "🚻",
        "category": "Sinh hoạt",
        "hands": 1,
        "how_to": "Chỉ duỗi thẳng ngón áp út hướng lên, gập 4 ngón còn lại.",
        "color": "#06b6d4",
    },
    "sleep": {
        "id": "sleep",
        "label_vi": "Đi ngủ / Nghỉ ngơi",
        "label_en": "Sleep / Rest",
        "emoji": "😴",
        "category": "Sinh hoạt",
        "hands": 1,
        "how_to": "Duỗi ngón cái, ngón áp út và ngón út; gập ngón trỏ và ngón giữa.",
        "color": "#6366f1",
    },
    "water": {
        "id": "water",
        "label_vi": "Nước lọc / Nước uống",
        "label_en": "Water",
        "emoji": "💧",
        "category": "Sinh hoạt",
        "hands": 1,
        "how_to": "Giơ 3 ngón trỏ, giữa, áp út khép sát vào nhau hướng lên, gập ngón cái và út.",
        "color": "#0ea5e9",
    },
    "need": {
        "id": "need",
        "label_vi": "Cần / Muốn",
        "label_en": "Need / Want",
        "emoji": "🪝",
        "category": "Sinh hoạt",
        "hands": 1,
        "how_to": "Uốn cong ngón trỏ thành hình móc câu (chữ X), gập gọn 4 ngón còn lại.",
        "color": "#f97316",
    },
    "coffee": {
        "id": "coffee",
        "label_vi": "Cà phê / Trà",
        "label_en": "Coffee / Tea",
        "emoji": "☕",
        "category": "Sinh hoạt",
        "hands": 1,
        "how_to": "Duỗi ngón cái, ngón giữa và ngón út; gập ngón trỏ và ngón áp út.",
        "color": "#d97706",
    },
    "cook": {
        "id": "cook",
        "label_vi": "Nấu ăn / Bếp núc",
        "label_en": "Cook / Kitchen",
        "emoji": "🍳",
        "category": "Sinh hoạt",
        "hands": 1,
        "how_to": "Duỗi 4 ngón cái, trỏ, giữa và áp út; chỉ gập ngón út xuống.",
        "color": "#fb923c",
    },

    # =========================================================================
    # 6. Nhóm Khẩn cấp (10)
    # =========================================================================
    "help": {
        "id": "help",
        "label_vi": "Cần giúp đỡ",
        "label_en": "Help Me",
        "emoji": "🆘",
        "category": "Khẩn cấp",
        "hands": 1,
        "how_to": "Giơ xòe 3 ngón giữa (trỏ, giữa, áp út) thẳng lên hoặc kết hợp 2 tay (mở + nắm đấm).",
        "color": "#ef4444",
    },
    "stop": {
        "id": "stop",
        "label_vi": "Dừng lại / Khoan đã",
        "label_en": "Stop / Halt",
        "emoji": "✋",
        "category": "Khẩn cấp",
        "hands": 1,
        "how_to": "Duỗi thẳng 4 ngón tay khép sát hướng lên và gập ngón cái vào lòng bàn tay.",
        "color": "#eab308",
    },
    "doctor": {
        "id": "doctor",
        "label_vi": "Bác sĩ / Bệnh viện",
        "label_en": "Doctor / Hospital",
        "emoji": "🏥",
        "category": "Khẩn cấp",
        "hands": 1,
        "how_to": "Duỗi thẳng ngón giữa và ngón áp út hướng lên, gập cái, trỏ và út.",
        "color": "#10b981",
    },
    "pain": {
        "id": "pain",
        "label_vi": "Bị đau / Bị thương",
        "label_en": "Pain / Hurt",
        "emoji": "🤕",
        "category": "Khẩn cấp",
        "hands": 1,
        "how_to": "Duỗi ngón cái và ngón áp út, gập ngón trỏ, ngón giữa và ngón út.",
        "color": "#f43f5e",
    },
    "tired": {
        "id": "tired",
        "label_vi": "Mệt mỏi / Kiệt sức",
        "label_en": "Tired / Exhausted",
        "emoji": "😫",
        "category": "Khẩn cấp",
        "hands": 1,
        "how_to": "Duỗi 3 ngón trỏ, giữa, áp út và xoay bàn tay chúc hướng xuống dưới.",
        "color": "#64748b",
    },
    "medicine": {
        "id": "medicine",
        "label_vi": "Thuốc / Uống thuốc",
        "label_en": "Medicine",
        "emoji": "💊",
        "category": "Khẩn cấp",
        "hands": 1,
        "how_to": "Duỗi thẳng ngón áp út và ngón út hướng lên; gập cái, trỏ và giữa.",
        "color": "#06b6d4",
    },
    "fever": {
        "id": "fever",
        "label_vi": "Bị sốt / Cảm lạnh",
        "label_en": "Fever / Sick",
        "emoji": "🤒",
        "category": "Khẩn cấp",
        "hands": 1,
        "how_to": "Duỗi ngón giữa và ngón út hướng lên; gập cái, trỏ và áp út.",
        "color": "#f97316",
    },
    "danger": {
        "id": "danger",
        "label_vi": "Nguy hiểm / Cảnh báo",
        "label_en": "Danger / Warning",
        "emoji": "⚠️",
        "category": "Khẩn cấp",
        "hands": 1,
        "how_to": "Duỗi ngón cái, trỏ, áp út và út; chỉ gập ngón giữa xuống.",
        "color": "#ef4444",
    },
    "emergency": {
        "id": "emergency",
        "label_vi": "Cấp cứu khẩn cấp",
        "label_en": "Emergency Stop",
        "emoji": "🚨",
        "category": "Khẩn cấp",
        "hands": 2,
        "how_to": "Hai tay: Giơ đồng thời cả 2 bàn tay ở tư thế Dừng lại (Stop + Stop).",
        "color": "#dc2626",
    },
    "hospital_help": {
        "id": "hospital_help",
        "label_vi": "Gọi xe cấp cứu",
        "label_en": "Call Ambulance",
        "emoji": "🚑",
        "category": "Khẩn cấp",
        "hands": 2,
        "how_to": "Hai tay: 1 tay giơ ký hiệu Bác sĩ kết hợp 1 tay giơ ký hiệu Cần giúp đỡ.",
        "color": "#ef4444",
    },

    # =========================================================================
    # 7. Nhóm Phương hướng (10)
    # =========================================================================
    "turn_left": {
        "id": "turn_left",
        "label_vi": "Rẽ trái / Bên trái",
        "label_en": "Turn Left",
        "emoji": "⬅️",
        "category": "Phương hướng",
        "hands": 1,
        "how_to": "Gập ngón cái, duỗi 4 ngón chính hướng nằm ngang sang bên trái.",
        "color": "#3b82f6",
    },
    "turn_right": {
        "id": "turn_right",
        "label_vi": "Rẽ phải / Bên phải",
        "label_en": "Turn Right",
        "emoji": "➡️",
        "category": "Phương hướng",
        "hands": 1,
        "how_to": "Gập ngón cái, duỗi 4 ngón chính hướng nằm ngang sang bên phải.",
        "color": "#3b82f6",
    },
    "go_forward": {
        "id": "go_forward",
        "label_vi": "Tiến lên / Đi thẳng",
        "label_en": "Go Forward",
        "emoji": "⬆️",
        "category": "Phương hướng",
        "hands": 1,
        "how_to": "Tạo dáng chữ L (ngón cái và ngón trỏ) rồi xoay ngang hướng sang trái.",
        "color": "#10b981",
    },
    "go_back": {
        "id": "go_back",
        "label_vi": "Quay lại / Phía sau",
        "label_en": "Go Back",
        "emoji": "↩️",
        "category": "Phương hướng",
        "hands": 1,
        "how_to": "Tạo dáng chữ L (ngón cái và ngón trỏ) rồi xoay ngang hướng sang phải.",
        "color": "#f59e0b",
    },
    "here": {
        "id": "here",
        "label_vi": "Ở đây / Vị trí này",
        "label_en": "Here",
        "emoji": "📌",
        "category": "Phương hướng",
        "hands": 1,
        "how_to": "Duỗi ngón cái và ngón trỏ (chữ L) rồi hướng bàn tay chúc xuống dưới.",
        "color": "#ec4899",
    },
    "there": {
        "id": "there",
        "label_vi": "Đằng kia / Chỗ đó",
        "label_en": "Over There",
        "emoji": "📍",
        "category": "Phương hướng",
        "hands": 1,
        "how_to": "Chỉ duỗi ngón trỏ hướng ngang sang bên phải, gập 4 ngón còn lại.",
        "color": "#6366f1",
    },
    "down": {
        "id": "down",
        "label_vi": "Đi xuống / Ở dưới",
        "label_en": "Down / Below",
        "emoji": "⬇️",
        "category": "Phương hướng",
        "hands": 1,
        "how_to": "Chỉ duỗi ngón trỏ chỉ thẳng xuống dưới, gập 4 ngón còn lại.",
        "color": "#0ea5e9",
    },
    "walk": {
        "id": "walk",
        "label_vi": "Đi bộ / Bước đi",
        "label_en": "Walk",
        "emoji": "🚶",
        "category": "Phương hướng",
        "hands": 1,
        "how_to": "Giơ 2 ngón trỏ và giữa tách hình chữ V nhưng hướng chúc xuống dưới như đôi chân.",
        "color": "#22c55e",
    },
    "stand_up": {
        "id": "stand_up",
        "label_vi": "Đứng lên",
        "label_en": "Stand Up",
        "emoji": "🧍",
        "category": "Phương hướng",
        "hands": 1,
        "how_to": "Khép sát 2 ngón trỏ và giữa song song rồi hướng thẳng xuống dưới.",
        "color": "#8b5cf6",
    },
    "sit_down": {
        "id": "sit_down",
        "label_vi": "Ngồi xuống",
        "label_en": "Sit Down",
        "emoji": "🪑",
        "category": "Phương hướng",
        "hands": 1,
        "how_to": "Duỗi cả 5 ngón tay khép sát 4 ngón chính và hướng lòng bàn tay chúc xuống dưới.",
        "color": "#14b8a6",
    },

    # =========================================================================
    # 8. Nhóm Xã hội (Gia đình, Bạn bè & Cộng đồng — 10)
    # =========================================================================
    "family": {
        "id": "family",
        "label_vi": "Gia đình",
        "label_en": "Family",
        "emoji": "👨‍👩‍👧‍👦",
        "category": "Xã hội",
        "hands": 2,
        "how_to": "Hai tay: Cả 2 bàn tay cùng tạo ký hiệu OK (OK + OK, chuẩn ASL Family).",
        "color": "#ec4899",
    },
    "friends": {
        "id": "friends",
        "label_vi": "Bạn bè",
        "label_en": "Friends",
        "emoji": "🫂",
        "category": "Xã hội",
        "hands": 2,
        "how_to": "Hai tay: Cả 2 bàn tay cùng chỉ ngón trỏ lên trên cạnh nhau (Tôi + Tôi).",
        "color": "#3b82f6",
    },
    "love_forever": {
        "id": "love_forever",
        "label_vi": "Yêu thương / Gắn kết",
        "label_en": "Deep Love",
        "emoji": "❤️",
        "category": "Xã hội",
        "hands": 2,
        "how_to": "Hai tay: Giơ đồng thời ký hiệu Tôi yêu bạn bằng cả hai bàn tay.",
        "color": "#f43f5e",
    },
    "promise": {
        "id": "promise",
        "label_vi": "Hứa / Cam kết",
        "label_en": "Promise",
        "emoji": "🤝",
        "category": "Xã hội",
        "hands": 2,
        "how_to": "Hai tay: Cả 2 bàn tay cùng giơ ngón út như móc ngoéo cam kết.",
        "color": "#a855f7",
    },
    "agree_together": {
        "id": "agree_together",
        "label_vi": "Đồng thuận / Hợp tác",
        "label_en": "Agree / Cooperate",
        "emoji": "👍",
        "category": "Xã hội",
        "hands": 2,
        "how_to": "Hai tay: Cả 2 bàn tay cùng giơ ngón cái hướng lên đồng ý (Tốt + Tốt).",
        "color": "#22c55e",
    },
    "strongly_disagree": {
        "id": "strongly_disagree",
        "label_vi": "Phản đối mạnh",
        "label_en": "Strongly Disagree",
        "emoji": "🙅",
        "category": "Xã hội",
        "hands": 2,
        "how_to": "Hai tay: Cả 2 bàn tay cùng chúc ngón cái xuống dưới phản đối.",
        "color": "#ef4444",
    },
    "teamwork": {
        "id": "teamwork",
        "label_vi": "Tập thể / Đồng đội",
        "label_en": "Team / Group",
        "emoji": "👥",
        "category": "Xã hội",
        "hands": 2,
        "how_to": "Hai tay: Cả 2 bàn tay cùng giơ 3 ngón giữa (Cần giúp đỡ + Cần giúp đỡ).",
        "color": "#0ea5e9",
    },
    "party": {
        "id": "party",
        "label_vi": "Liên hoan / Chúc mừng",
        "label_en": "Cheers / Party",
        "emoji": "🍻",
        "category": "Xã hội",
        "hands": 2,
        "how_to": "Hai tay: Cả 2 bàn tay tạo hình chữ C như đang cụng ly (Uống nước + Uống nước).",
        "color": "#f59e0b",
    },
    "feast": {
        "id": "feast",
        "label_vi": "Bữa tiệc / Ăn chung",
        "label_en": "Meal Together",
        "emoji": "🍽️",
        "category": "Xã hội",
        "hands": 2,
        "how_to": "Hai tay: Cả 2 bàn tay cùng chụm 5 đầu ngón (Ăn cơm + Ăn cơm).",
        "color": "#fb923c",
    },
    "contact_us": {
        "id": "contact_us",
        "label_vi": "Liên lạc / Kết nối",
        "label_en": "Keep in Touch",
        "emoji": "📲",
        "category": "Xã hội",
        "hands": 2,
        "how_to": "Hai tay: Cả 2 bàn tay cùng giơ ký hiệu Gọi cho tôi (Call Me + Call Me).",
        "color": "#14b8a6",
    },

    # =========================================================================
    # 9. Nhóm Hoạt động (Học tập, Công việc & Giải trí — 10)
    # =========================================================================
    "read": {
        "id": "read",
        "label_vi": "Đọc sách / Nghiên cứu",
        "label_en": "Read / Research",
        "emoji": "📖",
        "category": "Hoạt động",
        "hands": 1,
        "how_to": "Duỗi 3 ngón cái, trỏ, giữa rồi hướng bàn tay chúc xuống dưới như đang dò chữ.",
        "color": "#3b82f6",
    },
    "write": {
        "id": "write",
        "label_vi": "Viết / Ghi chép",
        "label_en": "Write / Note",
        "emoji": "✍️",
        "category": "Hoạt động",
        "hands": 1,
        "how_to": "Duỗi ngón cái, ngón trỏ và ngón áp út; gập ngón giữa và ngón út.",
        "color": "#6366f1",
    },
    "music": {
        "id": "music",
        "label_vi": "Âm nhạc / Ca hát",
        "label_en": "Music / Sing",
        "emoji": "🎵",
        "category": "Hoạt động",
        "hands": 1,
        "how_to": "Duỗi ngón trỏ và ngón út (kiểu Rock) rồi xoay ngang bàn tay hướng sang trái.",
        "color": "#ec4899",
    },
    "play": {
        "id": "play",
        "label_vi": "Chơi / Giải trí",
        "label_en": "Play / Game",
        "emoji": "🎮",
        "category": "Hoạt động",
        "hands": 1,
        "how_to": "Duỗi ngón cái và ngón út rồi xoay ngang bàn tay hướng sang trái.",
        "color": "#8b5cf6",
    },
    "airplane": {
        "id": "airplane",
        "label_vi": "Máy bay / Du lịch",
        "label_en": "Airplane / Travel",
        "emoji": "✈️",
        "category": "Hoạt động",
        "hands": 1,
        "how_to": "Duỗi 3 ngón cái, trỏ, giữa rồi xoay ngang bàn tay hướng sang phải.",
        "color": "#0ea5e9",
    },
    "vehicle": {
        "id": "vehicle",
        "label_vi": "Xe cộ / Di chuyển",
        "label_en": "Vehicle / Ride",
        "emoji": "🚗",
        "category": "Hoạt động",
        "hands": 1,
        "how_to": "Duỗi 3 ngón cái, trỏ, giữa rồi xoay ngang bàn tay hướng sang trái.",
        "color": "#14b8a6",
    },
    "work": {
        "id": "work",
        "label_vi": "Làm việc / Công việc",
        "label_en": "Work / Job",
        "emoji": "💼",
        "category": "Hoạt động",
        "hands": 2,
        "how_to": "Hai tay: Đặt đồng thời 2 nắm đấm thẳng đứng cạnh nhau (Xin lỗi + Xin lỗi).",
        "color": "#f59e0b",
    },
    "study": {
        "id": "study",
        "label_vi": "Học tập / Trường học",
        "label_en": "Study / School",
        "emoji": "🎓",
        "category": "Hoạt động",
        "hands": 2,
        "how_to": "Hai tay: Mở ngang cả 2 bàn tay như đang mở trang sách (Làm ơn + Làm ơn).",
        "color": "#2563eb",
    },
    "take_photo": {
        "id": "take_photo",
        "label_vi": "Chụp ảnh",
        "label_en": "Take Photo",
        "emoji": "📷",
        "category": "Hoạt động",
        "hands": 2,
        "how_to": "Hai tay: Cả 2 bàn tay tạo chữ L đối xứng như khung máy ảnh (Đúng + Đúng).",
        "color": "#10b981",
    },
    "shopping": {
        "id": "shopping",
        "label_vi": "Mua sắm",
        "label_en": "Shopping",
        "emoji": "🛍️",
        "category": "Hoạt động",
        "hands": 2,
        "how_to": "Hai tay: Cả 2 bàn tay cùng thực hiện ký hiệu Tiền (Tiền + Tiền).",
        "color": "#eab308",
    },

    # =========================================================================
    # 10. Nhóm Số & Thời gian (10)
    # =========================================================================
    "number_zero": {
        "id": "number_zero",
        "label_vi": "Số 0 / Không có",
        "label_en": "Number Zero",
        "emoji": "0️⃣",
        "category": "Số & Thời gian",
        "hands": 1,
        "how_to": "Uốn cong song song 4 ngón tay chạm đầu ngón cái tạo vòng tròn chữ O.",
        "color": "#64748b",
    },
    "number_three": {
        "id": "number_three",
        "label_vi": "Số 3 / Ba",
        "label_en": "Number Three",
        "emoji": "3️⃣",
        "category": "Số & Thời gian",
        "hands": 1,
        "how_to": "Duỗi thẳng ngón cái, ngón trỏ và ngón giữa hướng lên; gập áp út và út.",
        "color": "#3b82f6",
    },
    "number_four": {
        "id": "number_four",
        "label_vi": "Số 4 / Bốn",
        "label_en": "Number Four",
        "emoji": "4️⃣",
        "category": "Số & Thời gian",
        "hands": 1,
        "how_to": "Giơ xòe rộng 4 ngón tay chính tách nhau hướng lên, gập ngón cái vào trong.",
        "color": "#0ea5e9",
    },
    "number_six": {
        "id": "number_six",
        "label_vi": "Số 6 / Sáu",
        "label_en": "Number Six",
        "emoji": "6️⃣",
        "category": "Số & Thời gian",
        "hands": 1,
        "how_to": "Chạm đầu ngón cái vào đầu ngón út, duỗi thẳng 3 ngón trỏ, giữa, áp út.",
        "color": "#8b5cf6",
    },
    "number_seven": {
        "id": "number_seven",
        "label_vi": "Số 7 / Bảy",
        "label_en": "Number Seven",
        "emoji": "7️⃣",
        "category": "Số & Thời gian",
        "hands": 1,
        "how_to": "Duỗi thẳng ngón trỏ, ngón giữa và ngón út; gập ngón áp út chạm ngón cái.",
        "color": "#14b8a6",
    },
    "number_eight": {
        "id": "number_eight",
        "label_vi": "Số 8 / Tám",
        "label_en": "Number Eight",
        "emoji": "8️⃣",
        "category": "Số & Thời gian",
        "hands": 1,
        "how_to": "Duỗi thẳng ngón trỏ, ngón áp út và ngón út; gập ngón giữa chạm ngón cái.",
        "color": "#10b981",
    },
    "number_nine": {
        "id": "number_nine",
        "label_vi": "Số 9 / Chín",
        "label_en": "Number Nine",
        "emoji": "9️⃣",
        "category": "Số & Thời gian",
        "hands": 1,
        "how_to": "Duỗi ngón cái, ngón giữa, ngón áp út và ngón út; chỉ gập ngón trỏ xuống.",
        "color": "#6366f1",
    },
    "number_ten": {
        "id": "number_ten",
        "label_vi": "Số 10 / Mười",
        "label_en": "Number Ten",
        "emoji": "🔟",
        "category": "Số & Thời gian",
        "hands": 2,
        "how_to": "Hai tay: Giơ xòe cả 2 bàn tay mở rộng 10 ngón hướng lên (Xin chào + Xin chào).",
        "color": "#22c55e",
    },
    "before": {
        "id": "before",
        "label_vi": "Hôm qua / Trước đây",
        "label_en": "Yesterday / Before",
        "emoji": "⏪",
        "category": "Số & Thời gian",
        "hands": 1,
        "how_to": "Nắm 4 ngón tay, mở ngón cái và xoay bàn tay nằm ngang hướng sang trái.",
        "color": "#f59e0b",
    },
    "next_time": {
        "id": "next_time",
        "label_vi": "Ngày mai / Tiếp theo",
        "label_en": "Tomorrow / Next",
        "emoji": "⏩",
        "category": "Số & Thời gian",
        "hands": 1,
        "how_to": "Nắm 4 ngón tay, mở ngón cái và xoay bàn tay nằm ngang hướng sang phải.",
        "color": "#06b6d4",
    },
}

# Two-hand combinations: sorted pair of single-hand sign IDs -> (combined_sign_id, confidence)
TWO_HAND_COMBINATIONS: Dict[Tuple[str, str], Tuple[str, float]] = {
    tuple(sorted(("thank_you", "thank_you"))): ("congratulations", 0.97),
    tuple(sorted(("hello", "peace"))): ("nice_to_meet", 0.96),
    tuple(sorted(("peace", "peace"))): ("see_you_again", 0.96),
    tuple(sorted(("please", "thank_you"))): ("excuse_me", 0.95),
    tuple(sorted(("stop", "stop"))): ("emergency", 0.98),
    tuple(sorted(("doctor", "help"))): ("hospital_help", 0.97),
    tuple(sorted(("ok", "ok"))): ("family", 0.97),
    tuple(sorted(("point_one", "point_one"))): ("friends", 0.96),
    tuple(sorted(("i_love_you", "i_love_you"))): ("love_forever", 0.98),
    tuple(sorted(("wrong", "wrong"))): ("promise", 0.95),
    tuple(sorted(("yes_good", "yes_good"))): ("agree_together", 0.97),
    tuple(sorted(("no_bad", "no_bad"))): ("strongly_disagree", 0.96),
    tuple(sorted(("help", "help"))): ("teamwork", 0.96),
    tuple(sorted(("drink", "drink"))): ("party", 0.96),
    tuple(sorted(("eat", "eat"))): ("feast", 0.96),
    tuple(sorted(("call_me", "call_me"))): ("contact_us", 0.96),
    tuple(sorted(("sorry", "sorry"))): ("work", 0.96),
    tuple(sorted(("please", "please"))): ("study", 0.96),
    tuple(sorted(("correct", "correct"))): ("take_photo", 0.97),
    tuple(sorted(("money", "money"))): ("shopping", 0.96),
    tuple(sorted(("hello", "hello"))): ("number_ten", 0.98),
}


def ensure_model_exists() -> str:
    """Ensure the MediaPipe HandLandmarker model file exists locally."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 100000:
        print(f"Downloading MediaPipe HandLandmarker model to {MODEL_PATH}...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model download complete.")
    return MODEL_PATH


def _dist2d(a: Dict[str, float], b: Dict[str, float]) -> float:
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def _angle_deg(a: Dict[str, float], b: Dict[str, float], c: Dict[str, float]) -> float:
    """Compute angle ABC in degrees in 3D."""
    v1 = (a["x"] - b["x"], a["y"] - b["y"], a.get("z", 0.0) - b.get("z", 0.0))
    v2 = (c["x"] - b["x"], c["y"] - b["y"], c.get("z", 0.0) - b.get("z", 0.0))
    dot = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]
    n1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2 + v1[2] ** 2) + 1e-8
    n2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2 + v2[2] ** 2) + 1e-8
    cos_val = max(-1.0, min(1.0, dot / (n1 * n2)))
    return math.degrees(math.acos(cos_val))


def normalize_landmarks(landmarks: List[Dict[str, float]]) -> List[float]:
    """Convert 21 landmarks into a scale- and translation-invariant 42D feature vector."""
    wrist = landmarks[0]
    palm_size = _dist2d(landmarks[0], landmarks[9]) + 1e-6
    features: List[float] = []
    for lm in landmarks:
        features.append((lm["x"] - wrist["x"]) / palm_size)
        features.append((lm["y"] - wrist["y"]) / palm_size)
    return features


class SignLanguageDetector:
    def __init__(self) -> None:
        model_path = ensure_model_exists()
        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self.init_db()
        self.custom_signs = self.load_custom_signs()

    def init_db(self) -> None:
        """Initialize SQLite tables for custom gestures & detection logs."""
        with sqlite3.connect(DB_FILE) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS custom_signs (
                    id TEXT PRIMARY KEY,
                    label_vi TEXT NOT NULL,
                    label_en TEXT NOT NULL,
                    emoji TEXT DEFAULT '🖐️',
                    category TEXT DEFAULT 'Tùy chỉnh',
                    how_to TEXT DEFAULT 'Cử chỉ do người dùng tự huấn luyện',
                    color TEXT DEFAULT '#a855f7',
                    feature_vector TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS detection_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sign_id TEXT NOT NULL,
                    label_vi TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()

    def load_custom_signs(self) -> List[Dict[str, Any]]:
        try:
            with sqlite3.connect(DB_FILE) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT id, label_vi, label_en, emoji, category, how_to, color, feature_vector FROM custom_signs"
                )
                rows = cursor.fetchall()
                result = []
                for r in rows:
                    result.append({
                        "id": r[0],
                        "label_vi": r[1],
                        "label_en": r[2],
                        "emoji": r[3],
                        "category": r[4],
                        "how_to": r[5],
                        "color": r[6],
                        "hands": 1,
                        "feature_vector": json.loads(r[7]),
                        "is_custom": True,
                    })
                return result
        except Exception as e:
            print(f"Error loading custom signs: {e}")
            return []

    def save_custom_sign(
        self,
        sign_id: str,
        label_vi: str,
        label_en: str,
        emoji: str,
        how_to: str,
        landmarks: List[Dict[str, float]],
    ) -> Dict[str, Any]:
        features = normalize_landmarks(landmarks)
        with sqlite3.connect(DB_FILE) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO custom_signs (id, label_vi, label_en, emoji, category, how_to, color, feature_vector)
                VALUES (?, ?, ?, ?, 'Tùy chỉnh', ?, '#a855f7', ?)
                ON CONFLICT(id) DO UPDATE SET
                    label_vi = excluded.label_vi,
                    label_en = excluded.label_en,
                    emoji = excluded.emoji,
                    how_to = excluded.how_to,
                    feature_vector = excluded.feature_vector
            """, (sign_id, label_vi, label_en, emoji or "🖐️", how_to or "Ký hiệu tùy chỉnh", json.dumps(features)))
            conn.commit()
        self.custom_signs = self.load_custom_signs()
        return {
            "id": sign_id,
            "label_vi": label_vi,
            "label_en": label_en,
            "emoji": emoji or "🖐️",
            "category": "Tùy chỉnh",
            "how_to": how_to or "Ký hiệu tùy chỉnh",
            "color": "#a855f7",
            "hands": 1,
            "is_custom": True,
        }

    def delete_custom_sign(self, sign_id: str) -> bool:
        with sqlite3.connect(DB_FILE) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM custom_signs WHERE id = ?", (sign_id,))
            deleted = cursor.rowcount > 0
            conn.commit()
        self.custom_signs = self.load_custom_signs()
        return deleted

    def get_all_signs(self) -> List[Dict[str, Any]]:
        builtin = [{**v, "is_custom": False} for v in SIGN_DICTIONARY.values()]
        custom = [
            {k: v for k, v in s.items() if k != "feature_vector"}
            for s in self.custom_signs
        ]
        return builtin + custom

    def analyze_fingers(self, lm: List[Dict[str, float]]) -> Dict[str, Any]:
        """Determine extension state and geometric properties of all 5 fingers."""
        wrist = lm[0]
        palm_width = _dist2d(lm[5], lm[17]) + 1e-6
        palm_length = _dist2d(lm[0], lm[9]) + 1e-6
        scale = (palm_width + palm_length) * 0.5

        def is_finger_extended(mcp_idx: int, pip_idx: int, tip_idx: int) -> Tuple[bool, float]:
            dist_tip_wrist = _dist2d(lm[tip_idx], wrist)
            dist_pip_wrist = _dist2d(lm[pip_idx], wrist)
            dist_mcp_wrist = _dist2d(lm[mcp_idx], wrist)
            pip_angle = _angle_deg(lm[mcp_idx], lm[pip_idx], lm[tip_idx])
            ext = (
                dist_tip_wrist > dist_pip_wrist * 1.08
                and dist_tip_wrist > dist_mcp_wrist * 1.25
                and pip_angle > 130.0
            )
            return ext, pip_angle

        index_up, index_angle = is_finger_extended(5, 6, 8)
        middle_up, middle_angle = is_finger_extended(9, 10, 12)
        ring_up, ring_angle = is_finger_extended(13, 14, 16)
        pinky_up, pinky_angle = is_finger_extended(17, 18, 20)

        thumb_angle = _angle_deg(lm[1], lm[2], lm[4])
        thumb_ip_angle = _angle_deg(lm[2], lm[3], lm[4])
        dist_thumb_pinky_mcp = _dist2d(lm[4], lm[17]) / palm_width
        dist_thumb_index_mcp = _dist2d(lm[4], lm[5]) / palm_width
        dist_thumb_middle_pip = _dist2d(lm[4], lm[10]) / palm_width

        thumb_up = (
            thumb_angle > 135.0
            and thumb_ip_angle > 135.0
            and dist_thumb_pinky_mcp > 1.05
            and dist_thumb_index_mcp > 0.55
            and dist_thumb_middle_pip > 0.48
        )

        return {
            "thumb": thumb_up,
            "index": index_up,
            "middle": middle_up,
            "ring": ring_up,
            "pinky": pinky_up,
            "pip_angles": (index_angle, middle_angle, ring_angle, pinky_angle),
            "scale": scale,
            "palm_width": palm_width,
            "palm_length": palm_length,
        }

    def classify_single_hand(
        self, lm: List[Dict[str, float]], finger_info: Dict[str, Any]
    ) -> Tuple[Optional[str], float]:
        """Classify a single hand's 21 landmarks into one of 79 single-hand signs or custom signs."""
        # 1. Check custom user-trained signs first
        if self.custom_signs:
            feat = normalize_landmarks(lm)
            best_custom_id = None
            best_dist = 999.0
            for csign in self.custom_signs:
                target = csign["feature_vector"]
                if len(target) == len(feat):
                    d = math.sqrt(sum((a - b) ** 2 for a, b in zip(feat, target)) / len(feat))
                    if d < best_dist:
                        best_dist = d
                        best_custom_id = csign["id"]
            if best_custom_id is not None and best_dist < 0.22:
                conf = max(0.75, min(0.99, 1.0 - (best_dist / 0.30)))
                return best_custom_id, round(conf, 2)

        thumb = finger_info["thumb"]
        index = finger_info["index"]
        middle = finger_info["middle"]
        ring = finger_info["ring"]
        pinky = finger_info["pinky"]
        pw = finger_info["palm_width"]
        pip_angles = finger_info["pip_angles"]

        # 4-way hand orientation
        dx_palm = lm[9]["x"] - lm[0]["x"]
        dy_palm = lm[9]["y"] - lm[0]["y"]
        if abs(dx_palm) > abs(dy_palm) * 1.15:
            orientation = "side_left" if dx_palm < 0 else "side_right"
        elif dy_palm > 0.08 * pw:
            orientation = "down"
        else:
            orientation = "up"

        # Normalized pinch distances & finger spreads
        pinch_index = _dist2d(lm[4], lm[8]) / pw
        pinch_middle = _dist2d(lm[4], lm[12]) / pw
        pinch_ring = _dist2d(lm[4], lm[16]) / pw
        pinch_pinky = _dist2d(lm[4], lm[20]) / pw
        spread_4 = (
            _dist2d(lm[8], lm[12])
            + _dist2d(lm[12], lm[16])
            + _dist2d(lm[16], lm[20])
        ) / pw
        spread_3 = (_dist2d(lm[8], lm[12]) + _dist2d(lm[12], lm[16])) / pw

        # Special Check A: OK sign -> Thumb & Index pinched, Middle + Ring + Pinky extended
        if pinch_index < 0.40 and middle and ring and pinky and (not index) and pip_angles[0] > 45.0:
            return "ok", 0.98

        # Special Check B: Number Six -> Thumb & Pinky pinched, Index + Middle + Ring extended
        if pinch_pinky < 0.40 and index and middle and ring and (not pinky):
            return "number_six", 0.95

        # Special Check C: Number Seven pinch -> Thumb & Ring pinched, Index + Middle + Pinky extended
        if pinch_ring < 0.40 and index and middle and pinky and (not ring):
            return "number_seven", 0.95

        # Special Check D: Number Eight pinch -> Thumb & Middle pinched, Index + Ring + Pinky extended
        if pinch_middle < 0.40 and index and ring and pinky and (not middle):
            return "number_eight", 0.95

        # Special Check E: All 5 fingers non-extended special shapes (Eat / Zero / Small / Need / Shy)
        if not (thumb or index or middle or ring or pinky):
            # E1: Eat (O-bunched — all 5 fingertips bunched closely to a single point)
            if (
                pinch_index < 0.38
                and _dist2d(lm[8], lm[12]) / pw < 0.35
                and _dist2d(lm[12], lm[16]) / pw < 0.35
                and pinch_ring < 0.42
            ):
                return "eat", 0.94

            # E2: Number Zero (parallel curved O-ring touching thumb & index tip)
            if (
                pinch_index < 0.36
                and all(82.0 <= ang <= 128.0 for ang in pip_angles)
                and pinch_ring >= 0.42
            ):
                return "number_zero", 0.94

            # E3: Small / A Little (tiny thumb-index pinch, other 3 curled tightly)
            if (
                pinch_index < 0.36
                and 72.0 <= pip_angles[0] <= 128.0
                and all(ang < 70.0 for ang in pip_angles[1:])
            ):
                return "small", 0.93

            # E4: Need / Want (hooked index X-shape, other 3 curled tightly, thumb not pinched)
            if (
                pinch_index >= 0.38
                and 75.0 <= pip_angles[0] <= 128.0
                and all(ang < 70.0 for ang in pip_angles[1:])
            ):
                return "need", 0.93

            # E5: Shy / E-shape (all 4 main fingers half-curved, thumb tucked away)
            if pinch_index >= 0.38 and all(82.0 <= ang <= 128.0 for ang in pip_angles):
                return "shy", 0.92

        # Special Check F: Thumb open + 4 fingers half-curved -> Drink (C-cup) vs Angry (Claw-5)
        if (
            thumb
            and not (index or middle or ring or pinky)
            and all(88.0 <= ang <= 126.0 for ang in pip_angles)
        ):
            if spread_4 >= 1.25:
                return "angry", 0.93
            return "drink", 0.93

        # Case 1: All 4 main fingers extended (T, 1, 1, 1, 1)
        if index and middle and ring and pinky:
            if not thumb:
                if orientation == "down":
                    return "sad", 0.92
                if orientation == "side_left":
                    return "turn_left", 0.93
                if orientation == "side_right":
                    return "turn_right", 0.93
                if spread_4 >= 0.98:
                    return "number_four", 0.95
                return "stop", 0.94

            if orientation == "side_left":
                return "please", 0.94
            if orientation == "side_right":
                return "welcome", 0.94
            if orientation == "down":
                if spread_4 >= 0.98:
                    return "calm_down", 0.93
                return "sit_down", 0.93
            if spread_4 >= 0.98:
                return "hello", 0.98
            return "thank_you", 0.94

        # Case 2: Index + Middle extended, Ring + Pinky curled (T, 1, 1, 0, 0)
        if index and middle and (not ring) and (not pinky):
            if thumb:
                if orientation == "side_left":
                    return "vehicle", 0.93
                if orientation == "side_right":
                    return "airplane", 0.93
                if orientation == "down":
                    return "read", 0.93
                return "number_three", 0.95

            dist_im = _dist2d(lm[8], lm[12]) / pw
            if orientation == "side_left":
                return "look", 0.93
            if orientation == "down":
                if dist_im < 0.30:
                    return "stand_up", 0.93
                return "walk", 0.93

            # Crossed index & middle (R / Wish luck) - works for both Left & Right hands
            knuckle_dx = lm[5]["x"] - lm[9]["x"]
            tip_dx = lm[8]["x"] - lm[12]["x"]
            if tip_dx * knuckle_dx < 0 and abs(tip_dx) > 0.01 * pw:
                return "wish_luck", 0.93
            # Tight parallel index & middle (U / Name)
            if dist_im < 0.30:
                return "name", 0.94
            # Spread V-sign (Peace / Goodbye)
            return "peace", 0.96

        # Case 3: Only Index extended (T, 1, 0, 0, 0)
        if index and (not middle) and (not ring) and (not pinky):
            if thumb:
                if orientation == "side_left":
                    return "go_forward", 0.93
                if orientation == "side_right":
                    return "go_back", 0.93
                if orientation == "down":
                    return "here", 0.93
                return "correct", 0.95

            dx_idx = lm[8]["x"] - lm[5]["x"]
            dy_idx = lm[8]["y"] - lm[5]["y"]
            if orientation == "side_left" or (abs(dx_idx) > abs(dy_idx) * 1.15 and dx_idx < 0):
                return "you", 0.93
            if orientation == "side_right" or (abs(dx_idx) > abs(dy_idx) * 1.15 and dx_idx > 0):
                return "there", 0.93
            if orientation == "down" or dy_idx > 0.35 * pw:
                return "down", 0.93
            return "point_one", 0.94

        # Case 4: All 4 main fingers curled (T, 0, 0, 0, 0)
        if (not index) and (not middle) and (not ring) and (not pinky):
            dy_wrist = lm[4]["y"] - lm[0]["y"]
            dy_mcp = lm[4]["y"] - lm[5]["y"]
            thumb_reach = _dist2d(lm[4], lm[9]) / pw

            if thumb or thumb_reach > 0.65:
                if orientation == "up":
                    if dy_mcp < -0.75 * pw and dy_wrist < -0.20 * pw:
                        return "yes_good", 0.96
                    if dy_mcp > 0.25 * pw and dy_wrist > 0.15 * pw:
                        return "no_bad", 0.95
                    return "understand", 0.92
                if orientation == "side_left":
                    return "before", 0.92
                if orientation == "side_right":
                    return "next_time", 0.92
                if dy_mcp < -0.75 * pw and dy_wrist < -0.20 * pw:
                    return "yes_good", 0.95
                if dy_mcp > 0.25 * pw and dy_wrist > 0.15 * pw:
                    return "no_bad", 0.94
                return "understand", 0.92

            if orientation == "side_left":
                return "strong", 0.92
            if orientation == "side_right":
                return "secret", 0.92
            if orientation == "down":
                return "finish", 0.92
            return "sorry", 0.91

        # Case 5: Index + Middle + Ring extended (0, 1, 1, 1, 0)
        if (not thumb) and index and middle and ring and (not pinky):
            if orientation == "side_left":
                return "wait", 0.93
            if orientation == "side_right":
                return "more", 0.93
            if orientation == "down":
                return "tired", 0.92
            if spread_3 < 0.72:
                return "water", 0.93
            return "help", 0.94

        # Case 6: Orientation-aware two/three-finger combinations
        if thumb and (not index) and (not middle) and (not ring) and pinky:
            if orientation == "side_left":
                return "play", 0.93
            if orientation == "side_right":
                return "telephone", 0.93
            return "call_me", 0.95

        if thumb and index and (not middle) and (not ring) and pinky:
            if orientation == "side_left":
                return "freedom", 0.93
            return "i_love_you", 0.97

        if (not thumb) and index and (not middle) and (not ring) and pinky:
            if orientation == "side_left":
                return "music", 0.93
            return "awesome", 0.95

        # Case 7: Remaining 1-to-1 Finger Bitmasks (T, I, M, R, P)
        state_tuple = (thumb, index, middle, ring, pinky)
        bitmask_map: Dict[Tuple[bool, bool, bool, bool, bool], Tuple[str, float]] = {
            (False, False, False, False, True): ("wrong", 0.93),
            (False, True, False, True, False): ("maybe", 0.91),
            (False, False, True, True, True): ("question", 0.92),
            (False, False, True, False, False): ("dont_understand", 0.92),
            (True, True, True, False, True): ("happy", 0.94),
            (True, False, True, False, False): ("money", 0.92),
            (True, False, True, True, False): ("home", 0.92),
            (False, False, False, True, False): ("restroom", 0.91),
            (True, False, False, True, True): ("sleep", 0.93),
            (False, False, True, True, False): ("doctor", 0.92),
            (True, False, False, True, False): ("pain", 0.91),
            (False, True, True, False, True): ("number_seven", 0.94),
            (False, True, False, True, True): ("number_eight", 0.94),
            (True, False, True, True, True): ("number_nine", 0.93),
            (False, False, False, True, True): ("medicine", 0.92),
            (False, False, True, False, True): ("fever", 0.91),
            (True, False, True, False, True): ("coffee", 0.92),
            (True, True, False, True, False): ("write", 0.92),
            (True, True, False, True, True): ("danger", 0.93),
            (True, True, True, True, False): ("cook", 0.93),
        }

        if state_tuple in bitmask_map:
            return bitmask_map[state_tuple]

        return None, 0.0

    def _resolve_final_sign(
        self, single_hand_predictions: List[Tuple[str, float]]
    ) -> Tuple[Optional[str], float]:
        """Resolve single-hand or two-hand combined sign prediction."""
        if len(single_hand_predictions) == 2:
            s1, _ = single_hand_predictions[0]
            s2, _ = single_hand_predictions[1]
            sorted_pair = tuple(sorted((s1, s2)))
            if sorted_pair in TWO_HAND_COMBINATIONS:
                return TWO_HAND_COMBINATIONS[sorted_pair]
            pair_set = {s1, s2}
            if pair_set.intersection({"hello", "thank_you", "stop"}) and pair_set.intersection({"sorry", "yes_good"}):
                return "help", 0.97

        if single_hand_predictions:
            best = max(single_hand_predictions, key=lambda x: x[1])
            return best[0], best[1]

        return None, 0.0

    def _lookup_sign_meta(
        self, sign_id: Optional[str], confidence: float
    ) -> Optional[Dict[str, Any]]:
        if not sign_id:
            return None
        if sign_id in SIGN_DICTIONARY:
            return {
                **SIGN_DICTIONARY[sign_id],
                "confidence": confidence,
                "is_custom": False,
            }
        for csign in self.custom_signs:
            if csign["id"] == sign_id:
                meta = {k: v for k, v in csign.items() if k != "feature_vector"}
                meta["confidence"] = confidence
                return meta
        return None

    def process_image_bytes(self, image_bytes: bytes) -> Dict[str, Any]:
        t0 = time.perf_counter()
        np_arr = np.frombuffer(image_bytes, np.uint8)
        frame_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            return {"error": "Invalid image data", "hands": [], "detected_sign": None}
        return self.process_bgr_frame(frame_bgr, t0)

    def process_bgr_frame(self, frame_bgr: np.ndarray, t0: Optional[float] = None) -> Dict[str, Any]:
        if t0 is None:
            t0 = time.perf_counter()

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self.landmarker.detect(mp_image)

        hands_output: List[Dict[str, Any]] = []
        single_hand_predictions: List[Tuple[str, float]] = []

        if result.hand_landmarks:
            for idx, hand_lms in enumerate(result.hand_landmarks):
                handedness_label = "Right"
                handedness_score = 0.95
                if result.handedness and idx < len(result.handedness) and len(result.handedness[idx]) > 0:
                    handedness_label = result.handedness[idx][0].category_name
                    handedness_score = round(float(result.handedness[idx][0].score), 2)

                lm_list = [
                    {
                        "x": round(float(pt.x), 4),
                        "y": round(float(pt.y), 4),
                        "z": round(float(pt.z), 4),
                    }
                    for pt in hand_lms
                ]

                finger_info = self.analyze_fingers(lm_list)
                sign_id, conf = self.classify_single_hand(lm_list, finger_info)
                if sign_id:
                    single_hand_predictions.append((sign_id, conf))

                hands_output.append({
                    "handedness": handedness_label,
                    "score": handedness_score,
                    "landmarks": lm_list,
                    "fingers": {
                        "thumb": finger_info["thumb"],
                        "index": finger_info["index"],
                        "middle": finger_info["middle"],
                        "ring": finger_info["ring"],
                        "pinky": finger_info["pinky"],
                    },
                    "sign_id": sign_id,
                    "confidence": conf,
                })

        final_sign_id, final_confidence = self._resolve_final_sign(single_hand_predictions)
        detected_sign_meta = self._lookup_sign_meta(final_sign_id, final_confidence)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "hands": hands_output,
            "connections": HAND_CONNECTIONS,
            "detected_sign": detected_sign_meta,
            "latency_ms": latency_ms,
        }

    def process_landmarks_payload(self, hands_input: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Process 21-point hand landmarks through the Python geometric classifier."""
        t0 = time.perf_counter()
        hands_output: List[Dict[str, Any]] = []
        single_hand_predictions: List[Tuple[str, float]] = []

        for hand_item in hands_input:
            lm_list = hand_item.get("landmarks", [])
            if len(lm_list) != 21:
                continue
            handedness_label = hand_item.get("handedness", "Right")
            handedness_score = float(hand_item.get("score", 0.98))

            finger_info = self.analyze_fingers(lm_list)
            sign_id, conf = self.classify_single_hand(lm_list, finger_info)
            if sign_id:
                single_hand_predictions.append((sign_id, conf))

            hands_output.append({
                "handedness": handedness_label,
                "score": handedness_score,
                "landmarks": lm_list,
                "fingers": {
                    "thumb": finger_info["thumb"],
                    "index": finger_info["index"],
                    "middle": finger_info["middle"],
                    "ring": finger_info["ring"],
                    "pinky": finger_info["pinky"],
                },
                "sign_id": sign_id,
                "confidence": conf,
            })

        final_sign_id, final_confidence = self._resolve_final_sign(single_hand_predictions)
        detected_sign_meta = self._lookup_sign_meta(final_sign_id, final_confidence)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "hands": hands_output,
            "connections": HAND_CONNECTIONS,
            "detected_sign": detected_sign_meta,
            "latency_ms": latency_ms,
        }
