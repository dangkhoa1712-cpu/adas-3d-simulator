# Dataset Schema & Class Mapping Chuẩn (Nhiệm vụ B — ADAS Edge AI)

Tài liệu này quy định chuẩn dữ liệu thống nhất cho cả 3 nguồn dữ liệu:
1. **Synthetic (`test3d_synth`)**: Dữ liệu tổng hợp từ engine Panda3D / Test3D.
2. **Real (`real_ov5647`)**: Dữ liệu thu thực tế từ camera CSI OV5647 trên xe ADAS.
3. **Public (`public_adapted`)**: Dữ liệu chọn lọc từ các bộ công khai (nếu bổ sung).

---

## 1. Cấu trúc thư mục một phiên bản Dataset

```text
datasets/<dataset_name>_v<version>/
├── dataset_info.json          # Thông tin phiên bản, nguồn, kích thước, thống kê class
├── splits/
│   ├── train.txt              # Danh sách sample_id (chia theo scenario/session, KHÔNG chia ngẫu nhiên từng frame)
│   ├── val.txt
│   └── test.txt               # Tập test thực tế cố định được giữ riêng tại datasets/real_eval_locked/
├── images/
│   └── <sample_id>.jpg        # Ảnh RGB gốc sạch (không UI, không overlay), mặc định 640x480 (4:3)
├── masks_road/
│   └── <sample_id>.png        # Ảnh PNG 8-bit grayscale (1 kênh), cùng kích thước (H, W) với ảnh RGB
├── masks_lane/
│   └── <sample_id>.png        # Ảnh PNG 8-bit grayscale (1 kênh), cùng kích thước (H, W) với ảnh RGB
├── labels_det/
│   └── <sample_id>.txt        # Định dạng YOLO chuẩn hóa: class_id cx cy w h (tọa độ [0..1])
└── meta/
    └── <sample_id>.json       # Metadata đầy đủ + chi tiết bbox pixel, occlusion, task availability masks
```

---

## 2. Bảng mã Class (Class Mapping)

### 2.1. Road / Drivable Segmentation (`masks_road/<sample_id>.png`)
Phân biệt rõ **mặt đường trống có thể di chuyển an toàn** với **lề đường** và **vùng bị chiếm chỗ**:

| Giá trị Pixel | Tên Class | Ý nghĩa & Quy tắc gán nhãn | Ánh xạ Binary ADAS (`road_assessment.py`) |
|---:|---|---|---:|
| `0` | `off_road_or_blocked` | Ngoài mặt đường (cỏ, trời, lan can, cây) HOẶC vùng mặt đường đang bị phương tiện/vật cản che khuất/chiếm chỗ | `0` |
| `1` | `drivable_road` | Vùng mặt đường nhựa nằm trong biên đường (kể cả vạch kẻ trên đường) và **đang trống, có thể di chuyển** | `1` |
| `2` | `road_shoulder` | Lề đường nhựa nằm ngoài vạch biên đường (không thuộc làn chạy chính) | `0` |
| `255` | `ignore` | Vùng không xác định / không có nhãn (bị bỏ qua trong hàm Loss qua `ignore_index=255`) | — |

### 2.2. Lane Line Segmentation (`masks_lane/<sample_id>.png`)
Bảo toàn thông tin hình thái vạch phục vụ điều khiển giữ làn và phân biệt biên đường:

| Giá trị Pixel | Tên Class | Ý nghĩa | Ánh xạ Binary ADAS (`road_assessment.py`) |
|---:|---|---|---:|
| `0` | `background` | Không phải vạch kẻ đường (hoặc phần vạch bị xe phía trước che khuất) | `0` |
| `1` | `lane_divider_dashed` | Vạch phân làn đứt đoạn | `1` |
| `2` | `lane_divider_solid` | Vạch phân làn liền | `1` |
| `3` | `road_edge_solid` | Vạch biên (mép) đường liền | `1` |
| `4` | `road_edge_dashed` | Vạch biên đường đứt đoạn (nếu có) | `1` |
| `255` | `ignore` | Vùng không có nhãn vạch (dùng cho dataset thiếu nhãn lane, `ignore_index=255`) | — |

*(Ghi chú thiết kế Model: Có thể huấn luyện Head Lane ở chế độ 4/5-class hoặc 3-class `[background, lane_divider, road_edge]` hoặc binary tùy thực nghiệm, nhờ lưu trữ gốc 5 giá trị `0..4` không mất thông tin).*

### 2.3. Object Detection (`labels_det/<sample_id>.txt` & `meta/<sample_id>.json`)

| `class_id` | Tên Class | Nhóm gộp 2-Class (`vehicle` vs `obstacle`) | Nhóm gộp 1-Class (tương thích TriLiteNet cũ) |
|---:|---|---|---:|
| `0` | `car` | `0` (`vehicle`) | `0` (`traffic_object`) |
| `1` | `truck` | `0` (`vehicle`) | `0` (`traffic_object`) |
| `2` | `cone` | `1` (`obstacle`) | `0` (`traffic_object`) |
| `3` | `barrier` | `1` (`obstacle`) | `0` (`traffic_object`) |

Quy tắc lọc nhãn Bounding Box hợp lệ:
- Tọa độ hộp bao được tính từ **phần diện tích thực sự nhìn thấy** (`visible mask`) cắt trong khung hình `[0, W-1] × [0, H-1]`.
- Loại bỏ đối tượng bị che khuất hoàn toàn hoặc quá nhỏ/nhiễu: yêu cầu `visible_pixels >= 20`, `width_px >= 4`, `height_px >= 4`, và `visibility_ratio >= 0.08`.

---

## 3. Metadata Schema (`meta/<sample_id>.json`) & Hỗ trợ Masked Loss

Mỗi mẫu đi kèm file JSON chứa cờ `task_valid` để khi kết hợp dữ liệu thiếu nhãn một phần (ví dụ dữ liệu công khai chỉ có nhãn xe hoặc chỉ có nhãn làn), hàm Loss tự động mask nhiệm vụ thiếu mà **không bao giờ coi nhãn thiếu là background**:

```json
{
  "sample_id": "scn0012_f0003",
  "source": "test3d_synth",
  "dataset_version": "1.0",
  "scenario_id": "scn0012_curve_right_2lane",
  "session_id": "synth_batch_v1_scn0012",
  "frame_index": 3,
  "timestamp_s": 0.6,
  "seed": 10012,
  "image": {"width": 640, "height": 480, "channels": 3},
  "task_valid": {
    "road_seg": true,
    "lane_seg": true,
    "detection": true
  },
  "sim_only_metadata": {
    "is_simulated_ground_truth": true,
    "camera": {"pos": [0.02, 0.6, 1.23], "pitch_deg": -3.1, "yaw_deg": 0.4, "roll_deg": -0.2, "hfov_deg": 66.0},
    "ego": {"x": -1.62, "y": 18.0, "psi_deg": -2.5, "lane": 0, "lateral_offset_m": 0.13, "speed_ms": 6.0, "steering_deg": 1.2},
    "road": {"lanes": 2, "lane_width_m": 3.4, "curve": [10.0, 140.0, 6.5], "lane_style": "dashed", "edge_style": "solid"},
    "lighting": {"sun_hpr": [-42.0, -48.0, 0.0], "sun_intensity": 1.02, "ambient": 0.48, "fog_density": 0.0005}
  },
  "objects": [
    {
      "instance_id": 1,
      "class_id": 0,
      "class_name": "car",
      "group": "vehicle",
      "bbox_xyxy": [284, 212, 356, 274],
      "bbox_yolo": [0.5, 0.50625, 0.1125, 0.129167],
      "visible_pixels": 3890,
      "visibility_ratio": 0.94,
      "truncated": false,
      "sim_distance_m": 22.4,
      "sim_is_moving": true
    }
  ]
}
```
