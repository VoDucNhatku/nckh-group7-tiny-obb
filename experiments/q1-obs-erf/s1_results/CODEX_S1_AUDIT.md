**Verdict: CONDITIONAL FIX. Chưa GO cho `erf_obs`, chưa có bằng chứng bảo vệ đóng góp Q1.** Đã kiểm nguồn và suy luận tĩnh từ code; chưa tái chạy checkpoint.

**1. S1: hai head cho kết luận trái ngược**

Val: **936 ảnh, 12.003 GT**. Dưới đây là số JSON, làm tròn 5 chữ số:

| Head | Arm | AP | AP50 | AP75 | AP_vt | AP_t | AP_s | AP_m |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| nms | anchor_A2_s4 | .14287 | .42587 | .06147 | .04970 | .13728 | .20153 | .33383 |
| nms | baseline | .14500 | .42778 | .06041 | .05139 | .14030 | .20148 | .34830 |
| nms | erf_obs | **.14618** | **.43170** | .05874 | .05159 | **.14198** | **.20465** | .34754 |
| nms | floor | .14615 | .42955 | **.06181** | **.05180** | .14149 | .20144 | .34189 |
| nms | angle3 | .14549 | .42988 | .05941 | .04475 | .14062 | .20316 | .33996 |
| e2e | anchor_A2_s4 | .14261 | .42180 | .06005 | .05694 | .13992 | .19647 | .33253 |
| e2e | baseline | **.14554** | **.43170** | **.06131** | **.05872** | **.14255** | **.19928** | .33349 |
| e2e | erf_obs | .13252 | .41026 | .04852 | .04839 | .13089 | .17703 | **.34342** |
| e2e | floor | .12400 | .39549 | .03967 | .04918 | .12308 | .16958 | .29257 |
| e2e | angle3 | .13664 | .42163 | .04286 | .04659 | .13733 | .17947 | .32174 |

Nguồn: [S1 JSON, L2–138](</C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/q1-obs-erf/s1_results/S1_SEED4_FULL_RESULTS.json:2>).

So với **baseline sau fine-tune**, AP nms tăng **+0.1181 / +0.1148 / +0.0492 pp** cho ERF/floor/angle3; e2e giảm **−1.3021 / −2.1540 / −0.8900 pp**.

Baseline so với **anchor** tăng e2e **+0.2934 pp AP, +0.1786 pp AP_vt**. Đừng trộn hai comparator. `angle3` cũng không thắng toàn diện trên nms: AP_vt giảm **−0.6633 pp** so với baseline.

**2. Root cause: xác nhận được gì?**

**(a) Có khác biệt assignment–regression, nhưng tiền đề `floor=0.01` trong assigner sai.**

Ultralytics `8.4.174`:

- [tal.py:L390](https://github.com/ultralytics/ultralytics/blob/v8.4.174/ultralytics/utils/tal.py#L390) gọi `probiou()` mặc định **floor=0.0**, theo [metrics.py:L240](https://github.com/ultralytics/ultralytics/blob/v8.4.174/ultralytics/utils/metrics.py#L240).
- `align_metric` kết hợp classification và overlap tại L227–228; `target_scores` được chuẩn hóa từ chúng tại [tal.py:L169–176](https://github.com/ultralytics/ultralytics/blob/v8.4.174/ultralytics/utils/tal.py#L169).
- Assignment chạy trên **pixel** trước regression; regression dùng hộp chia stride tại [loss.py:L1109–1142](https://github.com/ultralytics/ultralytics/blob/v8.4.174/ultralytics/utils/loss.py#L1109).

[A2:L132–141](</C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/c11x/c11x_assign.py:132>) chỉ thay vùng ứng viên. [patch:L133–156](</C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/smoke_s1_train_v2.py:133>) chỉ thay `uloss.probiou` khi regression chạy. Vì vậy assignment vẫn dùng ProbIoU cũ. **Khác biệt này tồn tại; chưa chứng minh nó gây crash.** `angle3` không đổi metric mà vẫn crash.

**(b) Chưa thấy bug routing/stride/weight rõ ràng.**

- `selected_stride` broadcast rồi chọn bằng cùng `fg_mask` tại [L129–135](</C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/smoke_s1_train_v2.py:129>), khớp indexing regression.
- [E2ELoss:L1327–1344](https://github.com/ultralytics/ultralytics/blob/v8.4.174/ultralytics/utils/loss.py#L1327) gọi o2m rồi o2o **tuần tự**; cả hai chịu bản vá.
- [L112–115](</C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/smoke_s1_train_v2.py:112>) đặt `o2m_copy=final_o2m=0.1`; công thức decay upstream L1354 giữ nguyên **0.1/0.9**.
- [L278](</C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/smoke_s1_train_v2.py:278>) đặt angle gain 3 cho cả hai nhánh; không thấy lỗi riêng o2o.

Monkey-patch global dễ hỏng khi chạy đồng thời, nhưng batch hiện dùng tiến trình riêng.

**(c) Calibration/assignment instability là giả thuyết hợp lý, chưa phải chẩn đoán.**

O2o chọn một positive sau top-k; classification và regression cùng phụ thuộc `target_scores`. Head o2o nhận feature **detach**, còn o2m cập nhật backbone: [head.py:L194–203](https://github.com/ultralytics/ultralytics/blob/v8.4.174/ultralytics/nn/modules/head.py#L194). Do đó hai head có thể phản ứng khác nhau.

Nhưng hai head khác cả **tham số lẫn postprocessing**: nms thắng không chứng minh NMS cứu duplicate. AP75 e2e cũng giảm mạnh, nên localization vẫn là đối thủ giải thích. **24 epoch không chứng minh hội tụ; 4 epoch không chứng minh đổi loss “tất yếu” phá calibration.**

**3. Novelty và effect size**

ERF−floor nms chính xác **0.0000329441 AP = 0.003294 pp**. Floor hơn ERF ở AP_vt **0.02069 pp**, AP75 **0.30737 pp**.

**Chưa quan sát được ERF tách khỏi sửa floor một dòng.** Một seed, checkpoint khởi tạo thuận ProbIoU và bốn epoch không đủ kết luận tương đương; cũng không cho phép viện “quá ngắn” để bỏ qua null result. Chưa ablate riêng thành phần observability.

S0 không cứu được claim: replay gradient không phải detector training. README ghi `worsen=0`, nhưng `erf_fine/A0` là **0.005859375**; parity còn **ImportError**: [S0:L537–545](</C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/q1-obs-erf/s0_results/S0_PART2.json:537>), [L663–664](</C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/q1-obs-erf/s0_results/S0_PART2.json:663>). Novelty vẫn **chưa xác lập**.

**4. Một thí nghiệm tiếp theo: checkpoint replay, không train**

Dùng năm checkpoint hiện có, lấy **cùng prediction pool o2o trước top-k/cap**, chấm ba điều kiện:

1. Pipeline e2e gốc.
2. Thêm rotated NMS.
3. IoU-oracle reranking trên val, giữ nguyên box/class.

Khóa manifest 936/12.003, threshold và cap; áp cùng xử lý cho baseline. Không chuyển sang o2m khi thêm NMS. Oracle chỉ chẩn đoán, không phải kết quả triển khai.

**Gates đề xuất, khóa trước replay:**

- Reproduce AP gốc trong **±0.0001**; lệch thì dừng, sửa provenance/evaluator.
- **GO điều tra ranking/duplicate:** NMS hoặc oracle thu hẹp ≥**80%** khoảng cách ERF–baseline, residual ≤**0.002 AP**, AP_vt deficit ≤**0.002**.
- **KILL giải thích “chỉ calibration”:** cả hai can thiệp vẫn để residual ≥**0.010 AP**; chuyển điều tra localization/optimization.
- Khoảng giữa: chưa phân giải; **không mở batch 24 epoch**.

Oracle rescue không chứng minh sửa được bằng học; NMS rescue không chứng minh phương pháp còn NMS-free.

**5. Commit ngay? CÓ.**

Commit JSON và audit như **kết quả thăm dò, gồm negative result**, trên `exp/q1-obs-erf`. Kèm protocol/hash; sửa README vì anchor ghi lệch JSON và S0 được mô tả quá sạch. Không ghi “ERF thắng” hoặc “S1 passed”.

Tôi chưa tạo audit file hay commit; phiên này chỉ có quyền đọc.