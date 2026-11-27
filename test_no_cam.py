"""
Kịch bản kiểm thử Nhận diện 100 Ngôn ngữ Ký hiệu KHÔNG CẦN CAMERA (No-Cam Test Suite)
gồm 79 ký hiệu 1 bàn tay và 21 ký hiệu kết hợp 2 bàn tay thuộc 10 nhóm chủ đề.
"""
import sys
from typing import Dict, List, Any, Tuple
from sign_detector import SignLanguageDetector, SIGN_DICTIONARY

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def build_pose(
    fingers: Dict[str, bool],
    tight: bool = False,
    ok: bool = False,
    pinch_pinky: bool = False,
    o_bunched: bool = False,
    o_ring: bool = False,
    pinch_small: bool = False,
    hook_index: bool = False,
    e_curve: bool = False,
    c_cup: bool = False,
    claw_open: bool = False,
    crossed_im: bool = False,
    tight_im: bool = False,
    hand_sideways: bool = False,
    hand_sideways_right: bool = False,
    hand_down: bool = False,
    thumb_up: bool = False,
    thumb_down: bool = False,
) -> List[Dict[str, float]]:
    knuckle_gap = 0.056
    wrist = {"x": 0.5, "y": 0.78, "z": 0.0}
    mcp_x = [
        0.5 - 1.5 * knuckle_gap,
        0.5 - 0.5 * knuckle_gap,
        0.5 + 0.5 * knuckle_gap,
        0.5 + 1.5 * knuckle_gap,
    ]
    mcp_y = 0.56

    if o_bunched:
        thumb = [
            {"x": 0.44, "y": 0.68, "z": 0.0},
            {"x": 0.42, "y": 0.60, "z": 0.0},
            {"x": 0.44, "y": 0.53, "z": 0.0},
            {"x": 0.48, "y": 0.49, "z": 0.0},
        ]
    elif o_ring or pinch_small:
        thumb = [
            {"x": 0.44, "y": 0.68, "z": 0.0},
            {"x": 0.37, "y": 0.62, "z": 0.0},
            {"x": 0.31, "y": 0.54, "z": 0.0},
            {"x": 0.340, "y": 0.475, "z": 0.0},
        ]
    elif pinch_pinky:
        thumb = [
            {"x": 0.44, "y": 0.68, "z": 0.0},
            {"x": 0.48, "y": 0.63, "z": 0.0},
            {"x": 0.53, "y": 0.59, "z": 0.0},
            {"x": 0.575, "y": 0.55, "z": 0.0},
        ]
    elif thumb_down:
        thumb = [
            {"x": 0.43, "y": 0.66, "z": 0.0},
            {"x": 0.39, "y": 0.73, "z": 0.0},
            {"x": 0.37, "y": 0.81, "z": 0.0},
            {"x": 0.35, "y": 0.89, "z": 0.0},
        ]
    elif thumb_up:
        thumb = [
            {"x": 0.44, "y": 0.66, "z": 0.0},
            {"x": 0.40, "y": 0.56, "z": 0.0},
            {"x": 0.38, "y": 0.46, "z": 0.0},
            {"x": 0.36, "y": 0.36, "z": 0.0},
        ]
    elif ok:
        thumb = [
            {"x": 0.44, "y": 0.68, "z": 0.0},
            {"x": 0.40, "y": 0.60, "z": 0.0},
            {"x": 0.40, "y": 0.53, "z": 0.0},
            {"x": 0.425, "y": 0.48, "z": 0.0},
        ]
    elif fingers["thumb"]:
        thumb = [
            {"x": 0.44, "y": 0.69, "z": 0.0},
            {"x": 0.38, "y": 0.62, "z": 0.0},
            {"x": 0.32, "y": 0.55, "z": 0.0},
            {"x": 0.26, "y": 0.48, "z": 0.0},
        ]
    else:
        thumb = [
            {"x": 0.44, "y": 0.69, "z": 0.0},
            {"x": 0.42, "y": 0.62, "z": 0.0},
            {"x": 0.46, "y": 0.60, "z": 0.0},
            {"x": 0.49, "y": 0.61, "z": 0.0},
        ]

    def chain(idx: int, up: bool, fan: float) -> List[Dict[str, float]]:
        bx, by = mcp_x[idx], mcp_y
        if o_bunched:
            tx = 0.475 + idx * 0.008
            ty = 0.49
            return [
                {"x": bx, "y": by, "z": 0.0},
                {"x": bx, "y": by - 0.06, "z": 0.0},
                {"x": (bx + tx) * 0.5, "y": by - 0.08, "z": 0.0},
                {"x": tx, "y": ty, "z": 0.0},
            ]
        if o_ring:
            return [
                {"x": bx, "y": by, "z": 0.0},
                {"x": bx - 0.015, "y": by - 0.10, "z": 0.0},
                {"x": bx - 0.055, "y": by - 0.12, "z": 0.0},
                {"x": bx - 0.085, "y": by - 0.095, "z": 0.0},
            ]
        if pinch_small and idx == 0:
            return [
                {"x": bx, "y": by, "z": 0.0},
                {"x": bx - 0.015, "y": by - 0.10, "z": 0.0},
                {"x": bx - 0.055, "y": by - 0.12, "z": 0.0},
                {"x": bx - 0.085, "y": by - 0.095, "z": 0.0},
            ]
        if hook_index and idx == 0:
            return [
                {"x": bx, "y": by, "z": 0.0},
                {"x": bx, "y": by - 0.10, "z": 0.0},
                {"x": bx - 0.03, "y": by - 0.13, "z": 0.0},
                {"x": bx - 0.06, "y": by - 0.12, "z": 0.0},
            ]
        if e_curve:
            return [
                {"x": bx, "y": by, "z": 0.0},
                {"x": bx, "y": by - 0.10, "z": 0.0},
                {"x": bx - 0.03, "y": by - 0.13, "z": 0.0},
                {"x": bx - 0.06, "y": by - 0.11, "z": 0.0},
            ]
        if claw_open:
            return [
                {"x": bx, "y": by, "z": 0.0},
                {"x": bx + fan * 0.02, "y": by - 0.10, "z": 0.0},
                {"x": bx + fan * 0.035, "y": by - 0.13, "z": -0.04},
                {"x": bx + fan * 0.05, "y": by - 0.11, "z": -0.09},
            ]
        if c_cup:
            return [
                {"x": bx, "y": by, "z": 0.0},
                {"x": bx - 0.02, "y": by - 0.10, "z": 0.0},
                {"x": bx - 0.07, "y": by - 0.12, "z": 0.0},
                {"x": bx - 0.11, "y": by - 0.09, "z": 0.0},
            ]
        if ok and idx == 0:
            return [
                {"x": bx, "y": by, "z": 0.0},
                {"x": bx - 0.015, "y": by - 0.08, "z": 0.0},
                {"x": bx + 0.005, "y": by - 0.095, "z": 0.0},
                {"x": 0.428, "y": 0.482, "z": 0.0},
            ]
        if pinch_pinky and idx == 3:
            return [
                {"x": bx, "y": by, "z": 0.0},
                {"x": bx, "y": by - 0.06, "z": 0.0},
                {"x": 0.58, "y": 0.53, "z": 0.0},
                {"x": 0.578, "y": 0.552, "z": 0.0},
            ]
        if up:
            if crossed_im and idx in (0, 1):
                target_x = 0.488 if idx == 0 else 0.462
                return [
                    {"x": bx, "y": by, "z": 0.0},
                    {"x": (bx + target_x) * 0.5, "y": by - 0.095, "z": 0.0},
                    {"x": target_x, "y": by - 0.185, "z": 0.0},
                    {"x": target_x, "y": by - 0.275, "z": 0.0},
                ]
            if tight_im and idx in (0, 1):
                target_x = 0.465 if idx == 0 else 0.482
                return [
                    {"x": bx, "y": by, "z": 0.0},
                    {"x": target_x, "y": by - 0.095, "z": 0.0},
                    {"x": target_x, "y": by - 0.185, "z": 0.0},
                    {"x": target_x, "y": by - 0.275, "z": 0.0},
                ]
            ts = -fan * 0.018 if tight else fan * 0.028
            return [
                {"x": bx, "y": by, "z": 0.0},
                {"x": bx + ts * 0.33, "y": by - 0.095, "z": 0.0},
                {"x": bx + ts * 0.66, "y": by - 0.185, "z": 0.0},
                {"x": bx + ts, "y": by - 0.275, "z": 0.0},
            ]
        return [
            {"x": bx, "y": by, "z": 0.0},
            {"x": bx, "y": by - 0.055, "z": 0.0},
            {"x": bx, "y": by + 0.015, "z": 0.0},
            {"x": bx, "y": by + 0.045, "z": 0.0},
        ]

    pts = (
        [wrist]
        + thumb
        + chain(0, fingers["index"], -1.5)
        + chain(1, fingers["middle"], -0.5)
        + chain(2, fingers["ring"], 0.5)
        + chain(3, fingers["pinky"], 1.5)
    )

    if hand_sideways:
        # Rotate 90 degrees CCW around center (0.5, 0.55) -> points left
        cx, cy = 0.5, 0.55
        pts = [
            {"x": round(cx + (p["y"] - cy), 4), "y": round(cy - (p["x"] - cx), 4), "z": p["z"]}
            for p in pts
        ]
    elif hand_sideways_right:
        # Rotate 90 degrees CW around center (0.5, 0.55) -> points right
        cx, cy = 0.5, 0.55
        pts = [
            {"x": round(cx - (p["y"] - cy), 4), "y": round(cy + (p["x"] - cx), 4), "z": p["z"]}
            for p in pts
        ]
    elif hand_down:
        # Flip vertically around center y = 0.52
        cy = 0.52
        pts = [
            {"x": p["x"], "y": round(2 * cy - p["y"], 4), "z": p["z"]}
            for p in pts
        ]

    return pts


def _f(t: int, i: int, m: int, r: int, p: int) -> Dict[str, bool]:
    return {
        "thumb": bool(t),
        "index": bool(i),
        "middle": bool(m),
        "ring": bool(r),
        "pinky": bool(p),
    }


# 79 Single-hand pose definitions (sign_id -> (fingers, opts))
SINGLE_HAND_POSES: Dict[str, Tuple[Dict[str, bool], Dict[str, Any]]] = {
    # 1. Chào hỏi (6 single)
    "hello": (_f(1, 1, 1, 1, 1), {}),
    "thank_you": (_f(1, 1, 1, 1, 1), {"tight": True}),
    "peace": (_f(0, 1, 1, 0, 0), {}),
    "sorry": (_f(0, 0, 0, 0, 0), {}),
    "please": (_f(1, 1, 1, 1, 1), {"hand_sideways": True}),
    "welcome": (_f(1, 1, 1, 1, 1), {"hand_sideways_right": True}),

    # 2. Phản hồi (10 single)
    "yes_good": (_f(1, 0, 0, 0, 0), {"thumb_up": True}),
    "no_bad": (_f(1, 0, 0, 0, 0), {"thumb_down": True}),
    "ok": (_f(1, 0, 1, 1, 1), {"ok": True}),
    "correct": (_f(1, 1, 0, 0, 0), {}),
    "wrong": (_f(0, 0, 0, 0, 1), {}),
    "maybe": (_f(0, 1, 0, 1, 0), {}),
    "finish": (_f(0, 0, 0, 0, 0), {"hand_down": True}),
    "small": (_f(0, 0, 0, 0, 0), {"pinch_small": True}),
    "wait": (_f(0, 1, 1, 1, 0), {"hand_sideways": True}),
    "more": (_f(0, 1, 1, 1, 0), {"hand_sideways_right": True}),

    # 3. Giao tiếp (10 single)
    "point_one": (_f(0, 1, 0, 0, 0), {}),
    "you": (_f(0, 1, 0, 0, 0), {"hand_sideways": True}),
    "call_me": (_f(1, 0, 0, 0, 1), {}),
    "question": (_f(0, 0, 1, 1, 1), {}),
    "understand": (_f(1, 0, 0, 0, 0), {}),
    "dont_understand": (_f(0, 0, 1, 0, 0), {}),
    "name": (_f(0, 1, 1, 0, 0), {"tight_im": True}),
    "look": (_f(0, 1, 1, 0, 0), {"hand_sideways": True}),
    "secret": (_f(0, 0, 0, 0, 0), {"hand_sideways_right": True}),
    "telephone": (_f(1, 0, 0, 0, 1), {"hand_sideways_right": True}),

    # 4. Cảm xúc (10 single)
    "i_love_you": (_f(1, 1, 0, 0, 1), {}),
    "happy": (_f(1, 1, 1, 0, 1), {}),
    "sad": (_f(0, 1, 1, 1, 1), {"hand_down": True}),
    "wish_luck": (_f(0, 1, 1, 0, 0), {"crossed_im": True}),
    "awesome": (_f(0, 1, 0, 0, 1), {}),
    "calm_down": (_f(1, 1, 1, 1, 1), {"hand_down": True}),
    "strong": (_f(0, 0, 0, 0, 0), {"hand_sideways": True}),
    "shy": (_f(0, 0, 0, 0, 0), {"e_curve": True}),
    "angry": (_f(1, 0, 0, 0, 0), {"claw_open": True}),
    "freedom": (_f(1, 1, 0, 0, 1), {"hand_sideways": True}),

    # 5. Sinh hoạt (10 single)
    "eat": (_f(0, 0, 0, 0, 0), {"o_bunched": True}),
    "drink": (_f(1, 0, 0, 0, 0), {"c_cup": True}),
    "money": (_f(1, 0, 1, 0, 0), {}),
    "home": (_f(1, 0, 1, 1, 0), {}),
    "restroom": (_f(0, 0, 0, 1, 0), {}),
    "sleep": (_f(1, 0, 0, 1, 1), {}),
    "water": (_f(0, 1, 1, 1, 0), {"tight": True}),
    "need": (_f(0, 0, 0, 0, 0), {"hook_index": True}),
    "coffee": (_f(1, 0, 1, 0, 1), {}),
    "cook": (_f(1, 1, 1, 1, 0), {}),

    # 6. Khẩn cấp (8 single)
    "help": (_f(0, 1, 1, 1, 0), {}),
    "stop": (_f(0, 1, 1, 1, 1), {"tight": True}),
    "doctor": (_f(0, 0, 1, 1, 0), {}),
    "pain": (_f(1, 0, 0, 1, 0), {}),
    "tired": (_f(0, 1, 1, 1, 0), {"hand_down": True}),
    "medicine": (_f(0, 0, 0, 1, 1), {}),
    "fever": (_f(0, 0, 1, 0, 1), {}),
    "danger": (_f(1, 1, 0, 1, 1), {}),

    # 7. Phương hướng (10 single)
    "turn_left": (_f(0, 1, 1, 1, 1), {"hand_sideways": True}),
    "turn_right": (_f(0, 1, 1, 1, 1), {"hand_sideways_right": True}),
    "go_forward": (_f(1, 1, 0, 0, 0), {"hand_sideways": True}),
    "go_back": (_f(1, 1, 0, 0, 0), {"hand_sideways_right": True}),
    "here": (_f(1, 1, 0, 0, 0), {"hand_down": True}),
    "there": (_f(0, 1, 0, 0, 0), {"hand_sideways_right": True}),
    "down": (_f(0, 1, 0, 0, 0), {"hand_down": True}),
    "walk": (_f(0, 1, 1, 0, 0), {"hand_down": True}),
    "stand_up": (_f(0, 1, 1, 0, 0), {"hand_down": True, "tight_im": True}),
    "sit_down": (_f(1, 1, 1, 1, 1), {"hand_down": True, "tight": True}),

    # 9. Hoạt động (6 single)
    "read": (_f(1, 1, 1, 0, 0), {"hand_down": True}),
    "write": (_f(1, 1, 0, 1, 0), {}),
    "music": (_f(0, 1, 0, 0, 1), {"hand_sideways": True}),
    "play": (_f(1, 0, 0, 0, 1), {"hand_sideways": True}),
    "airplane": (_f(1, 1, 1, 0, 0), {"hand_sideways_right": True}),
    "vehicle": (_f(1, 1, 1, 0, 0), {"hand_sideways": True}),

    # 10. Số & Thời gian (9 single)
    "number_zero": (_f(0, 0, 0, 0, 0), {"o_ring": True}),
    "number_three": (_f(1, 1, 1, 0, 0), {}),
    "number_four": (_f(0, 1, 1, 1, 1), {}),
    "number_six": (_f(0, 1, 1, 1, 0), {"pinch_pinky": True}),
    "number_seven": (_f(0, 1, 1, 0, 1), {}),
    "number_eight": (_f(0, 1, 0, 1, 1), {}),
    "number_nine": (_f(1, 0, 1, 1, 1), {}),
    "before": (_f(1, 0, 0, 0, 0), {"hand_sideways": True}),
    "next_time": (_f(1, 0, 0, 0, 0), {"hand_sideways_right": True}),
}

# 21 Two-hand sign definitions: (expected_id, left_sign_id, right_sign_id)
TWO_HAND_TEST_CASES: List[Tuple[str, str, str]] = [
    # 1. Chào hỏi (4 two-hand)
    ("congratulations", "thank_you", "thank_you"),
    ("nice_to_meet", "hello", "peace"),
    ("see_you_again", "peace", "peace"),
    ("excuse_me", "please", "thank_you"),

    # 6. Khẩn cấp (2 two-hand)
    ("emergency", "stop", "stop"),
    ("hospital_help", "doctor", "help"),

    # 8. Xã hội (10 two-hand)
    ("family", "ok", "ok"),
    ("friends", "point_one", "point_one"),
    ("love_forever", "i_love_you", "i_love_you"),
    ("promise", "wrong", "wrong"),
    ("agree_together", "yes_good", "yes_good"),
    ("strongly_disagree", "no_bad", "no_bad"),
    ("teamwork", "help", "help"),
    ("party", "drink", "drink"),
    ("feast", "eat", "eat"),
    ("contact_us", "call_me", "call_me"),

    # 9. Hoạt động (4 two-hand)
    ("work", "sorry", "sorry"),
    ("study", "please", "please"),
    ("take_photo", "correct", "correct"),
    ("shopping", "money", "money"),

    # 10. Số & Thời gian (1 two-hand)
    ("number_ten", "hello", "hello"),
]


def _shift_x(lms: List[Dict[str, float]], dx: float) -> List[Dict[str, float]]:
    return [{"x": round(p["x"] + dx, 4), "y": p["y"], "z": p["z"]} for p in lms]


def run_tests() -> None:
    detector = SignLanguageDetector()
    total_dict = len(SIGN_DICTIONARY)
    all_test_ids = list(SINGLE_HAND_POSES.keys()) + [t[0] for t in TWO_HAND_TEST_CASES]
    missing = set(SIGN_DICTIONARY.keys()) - set(all_test_ids)
    extra = set(all_test_ids) - set(SIGN_DICTIONARY.keys())

    print("=" * 92)
    print(f"KIỂM THỬ NHẬN DIỆN {total_dict} NGÔN NGỮ KÝ HIỆU KHÔNG CẦN CAMERA (NO-CAM TEST SUITE)")
    print(f"Từ điển: {total_dict} ký hiệu | 1 bàn tay: {len(SINGLE_HAND_POSES)} | 2 bàn tay: {len(TWO_HAND_TEST_CASES)}")
    print("=" * 92)

    if missing or extra or total_dict != 100:
        print(f"[ERROR] Lệch số lượng ký hiệu! total={total_dict}, missing={missing}, extra={extra}")
        sys.exit(1)

    passed = 0
    failed_items: List[str] = []

    # 1. Test 79 Single-Hand Signs
    for idx, (expected_id, (f_state, opts)) in enumerate(SINGLE_HAND_POSES.items(), start=1):
        lms = build_pose(f_state, **opts)
        res = detector.process_landmarks_payload([
            {"handedness": "Right", "score": 0.98, "landmarks": lms}
        ])
        det = res["detected_sign"]
        actual_id = det["id"] if det else None
        ok_match = actual_id == expected_id
        if ok_match:
            passed += 1
            status = "PASS"
        else:
            status = "FAIL"
            failed_items.append(f"{expected_id} -> got {actual_id}")
        label_str = f"{det['label_vi']} ({det['label_en']})" if det else "None"
        conf_str = f"{int(det['confidence'] * 100)}%" if det else "0%"
        print(f"{idx:3d}. [{status}] [1T] Kỳ vọng: {expected_id:18s} | Nhận diện: {str(actual_id):18s} | {label_str:38s} | {conf_str}")

    # 2. Test 21 Two-Hand Signs
    offset = len(SINGLE_HAND_POSES)
    for idx, (expected_id, left_id, right_id) in enumerate(TWO_HAND_TEST_CASES, start=offset + 1):
        f1, o1 = SINGLE_HAND_POSES[left_id]
        f2, o2 = SINGLE_HAND_POSES[right_id]
        lms_left = _shift_x(build_pose(f1, **o1), -0.18)
        lms_right = _shift_x(build_pose(f2, **o2), +0.18)
        res = detector.process_landmarks_payload([
            {"handedness": "Left", "score": 0.98, "landmarks": lms_left},
            {"handedness": "Right", "score": 0.98, "landmarks": lms_right},
        ])
        det = res["detected_sign"]
        actual_id = det["id"] if det else None
        ok_match = actual_id == expected_id
        if ok_match:
            passed += 1
            status = "PASS"
        else:
            status = "FAIL"
            failed_items.append(f"{expected_id} ({left_id}+{right_id}) -> got {actual_id}")
        label_str = f"{det['label_vi']} ({det['label_en']})" if det else "None"
        conf_str = f"{int(det['confidence'] * 100)}%" if det else "0%"
        print(f"{idx:3d}. [{status}] [2T] Kỳ vọng: {expected_id:18s} | Nhận diện: {str(actual_id):18s} | {label_str:38s} | {conf_str}")

    total_tests = len(all_test_ids)
    print("-" * 92)
    print(f"Kết quả tổng hợp: Đạt {passed}/{total_tests} ký hiệu ({round(passed * 100 / total_tests, 1)}%).")
    if failed_items:
        print("Các ký hiệu thất bại:", failed_items)
        sys.exit(1)


if __name__ == "__main__":
    run_tests()
