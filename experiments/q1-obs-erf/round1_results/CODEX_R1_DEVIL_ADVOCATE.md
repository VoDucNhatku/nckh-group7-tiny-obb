**Verdict: `CONDITIONAL_SYNERGY_TEST`. Round‑1 trượt gate; chưa đủ căn cứ mở xác nhận hay claim Q1.** Đã kiểm năm file, suy luận và chạy CPU probes; chưa tái chạy detector đầy đủ.

**1. Lỗi mã cần xử lý trước L4**

- **Khởi tạo chung chưa được bảo đảm.** [Train:L421](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/round1_train.py:421>) tạo OBB trước khi truyền seed vào `train()`. Đường [Ultralytics load/train](https://github.com/ultralytics/ultralytics/blob/v8.4.174/ultralytics/engine/model.py#L789) chuyển lại module này, gồm angle head không có trong COCO. Phải seed **trước constructor**, kiểm hash toàn bộ weights ban đầu giữa các arm.

- **`self_energy_1d` đúng; `m=8` phá tính dừng tại GT.** Công thức self-energy khớp tích phân SciPy, sai số ≤2,3×10⁻¹⁶. Đổi stride↔pixel đúng. Tuy nhiên, probe trực tiếp [cross-energy/Tanimoto](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/round1_train.py:46>) cho:

| GT khớp prediction | Similarity, m=8 | Gradient loss theo cạnh, mỗi pixel |
|---|---:|---:|
| 2×2 | 0,9999999 | ≈0 |
| 4×4 | 0,9999443 | +0,0000748 |
| 4×24 | 0,9976723 | chiều dài **+0,003033** |

Với GT 4×24, co prediction xuống **4×23,8** lại tăng similarity lên **0,9979265**. `m=32` trả ≈1, gradient ≈10⁻⁸. Đây là bias co hộp đã đo, chưa chứng minh nguyên nhân AP. Clamp còn có thể che overshoot. Bộ `(0.06, 0.35 px, 0.50, 0.60)` chưa có ablation; bandwidth dựa GT khiến **toàn hàm không đối xứng khi hoán đổi prediction/GT**, dù kernel cố định đối xứng.

- **H2 không cô lập riêng alignment.** [Patch:L244](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/round1_train.py:244>) đổi cả hai assigner, ownership, soft targets và normalization. [Upstream:L1006](https://github.com/ultralytics/ultralytics/blob/v8.4.174/ultralytics/utils/loss.py#L1006) dùng `max(target_scores.sum(),1)` chia BCE. Vì vậy thay similarity có thể đổi gradient background, cùng trọng số regression/L1/angle. Chưa log thì chưa biết hướng hoặc độ lớn; gain chưa chứng minh “đồng bộ metric” là cơ chế.

- **H3 có lỗi rõ ràng.** [L183–211](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/round1_train.py:183>): `lw` nằm cả tử lẫn mẫu từng level nên **triệt tiêu**. CPU đặt cùng lỗi tại P3/P4/P5 đều cho box distillation **0,0625**. `sin²(2Δθ)` cho loss≈0 khi lệch **90°**, dù chưa đổi cạnh. Peak 3×3 không bảo đảm một positive/GT; plateau còn giữ tất cả vị trí.

YOLO26 có [`reg_max=1`](https://github.com/ultralytics/ultralytics/blob/v8.4.174/ultralytics/cfg/models/26/yolo26-obb.yaml#L8): H3 đang khớp **ltrb trực tiếp**, không phải phân phối DFL; chưa chuẩn hóa theo pixel/kích thước. [L270](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/round1_train.py:270>) bỏ KD khỏi loss log.

Thêm KD **không bảo đảm** gradient norm tăng: còn góc giữa gradient và clipping. Teacher/feature detach chặn gradient KD trực tiếp vào o2m/backbone, nhưng [clipping toàn model](https://github.com/ultralytics/ultralytics/blob/v8.4.174/ultralytics/engine/trainer.py#L840) vẫn tạo coupling. Cần log norm, cosine, clipping và update từng nhánh.

Runner còn [skip theo sự tồn tại `completion.json`](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/run_round1_l4.py:42>), chưa kiểm `complete`, code hash hay protocol.

**2. Effect size: không arm nào thắng gate**

Số **%**, mỗi ô **e2e / nms**, từ [SUMMARY](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/q1-obs-erf/round1_results/ROUND1_L4_SUMMARY.json:14>).

| Arm | AP | AP50 | AP75 | AP_vt |
|---|---:|---:|---:|---:|
| C0 | 11,684 / 12,224 | 34,529 / 36,378 | 4,504 / 5,161 | 2,990 / 3,148 |
| C1 | 11,993 / 11,716 | 35,161 / 35,396 | 5,277 / 4,733 | 3,816 / 3,548 |
| H1 | 11,812 / 12,324 | 35,202 / 36,369 | 5,332 / 4,935 | 4,313 / 4,414 |
| H2 | 12,413 / 12,578 | 35,941 / 37,458 | 5,326 / 4,950 | 4,263 / 4,329 |
| H3 | 12,389 / 12,347 | 37,316 / 37,060 | 4,925 / 5,183 | 3,752 / 3,702 |

H2−C0 đạt **+0,729/+1,273 pp AP/AP_vt**; H2−C1 chỉ **+0,420/+0,447**: **FAIL**. NMS **+0,862/+0,782** so C1 không thay endpoint e2e.

H3−C0 đạt **+0,705 AP, +2,787 AP50, +0,762 AP_vt**; H3−C1 **+0,397/−0,064**: **FAIL**. Gap e2e−nms **+0,042 pp** chưa chứng minh geometry tốt hơn; C1 cũng dương **+0,276**.

H1 mới cao nhất AP_vt/AP75 e2e. H2 cao nhất AP_t **12,082%**; H3 cao nhất AP_m **32,217%**, nhưng AP_s **18,487%** vẫn dưới C1 **18,538%**.

[Log 24 epoch:L43–56](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/2026-11-07-c11x-seeds1to5/log.md:43>): ΔAP A2−A0 seed 4/5 là **+0,634/+0,144 pp**. CSV tương ứng cho range AP của A2 **0,544 pp**, A0 **0,054 pp**; nhóm 1–3 A2 **0,920 pp**. Không gộp hai nhóm vì R0 lệch val **−1,86 pp**.

Đây là **test lịch sử**, khác val Round‑1: chỉ cảnh báo độ lớn, không cung cấp p-value. Một seed chưa đo training variance; 12.003 GT không độc lập. Gain hoàn toàn có thể mất ở epoch 24. Đổi horizon còn đổi LR và lịch o2m/o2o: phải train 24 epoch ngay từ đầu.

**3. H2+H3: thử có điều kiện**

Teacher H2 tốt hơn trên NMS không bảo đảm peak đúng hơn. Distillation khác ownership có thể tăng duplicate hoặc giảm AP75/AP_vt. Sửa level/angle trước; giữ `conf_thr=.20`, `lambda=.25`. Decoded-box `S_sym` đáng ablate **sau**, khi quadrature đã đạt kiểm tra; chưa đổi thêm objective trong phép factorial đầu.

**4. Ma trận tiếp theo — gates `[design]`**

Giữ A2/recipe/init chung đã hash; val cố định, hai head, checkpoint epoch 12/24; chưa mở P2.

Định nghĩa:

- **Q:** H2 dùng `m=32`; CPU grid size/aspect/angle phải lệch `m=128` ≤10⁻⁴ về similarity và gradient/pixel, nếu trượt thì dừng.
- **F:** H3 sửa normalization level; angle dùng `sin²Δθ` `[design]`.
- **R:** H2Q giữ routing, dùng target/normalization ProbIoU trên positives đã chọn.
- **G0/G2:** C0/H2Q bỏ KD, scale supervised o2o để khớp norm gradient tổng giả định có F trên cùng batch.

| Batch | Arms | Seeds | Epoch | CU ước lượng |
|---|---|---|---:|---:|
| D | C0, C1, H2Q, H3F, H2Q+H3F, R, G0, G2 | 4,5,6 | 24 | 62,4 |
| C, chỉ khi D đạt | C0, C1, W, control tương ứng | 7–11 | 24 | 52,0 |

**Gate D:** mean e2e AP/AP_vt ≥**+0,50 pp so cả C0/C1**, từng seed dương; AP75 không giảm quá **0,20 pp**. Combo còn phải hơn H2Q **≥0,20 pp AP**, không mất AP_vt/AP75 quá **0,10 pp**.

Chọn W đạt gate theo cải thiện nhỏ nhất lớn nhất; control là R/G0/G2 tương ứng H2Q/H3F/combo.

**GO xác nhận:** batch C giữ gate, CI đồng thời 95% paired scene+seed dương so hai control. Claim distillation còn phải thắng G0/G2. Trượt: **KILL mở rộng**, không đổi endpoint.

Tổng **≈114,4 CU**, còn **≈80,02 CU** theo đơn giá bạn đưa; benchmark lại chi phí Q. **Novelty và band venue vẫn chưa xác lập.**