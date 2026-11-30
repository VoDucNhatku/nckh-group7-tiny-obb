**Chốt hướng tiếp theo: kiểm chứng sự xung đột giữa giám sát chất lượng và chọn một đại diện `o2o`; dùng geometry làm đối chứng factorial. Chưa khóa “đột phá Q1”.**

Hai gate không cho phép tiếp tục hai thesis cũ, nhưng chữ **“FAILED cleanly” quá mạnh**.

**1. Hai KILL có phạm vi**

Candidate 2: **KILL khỏi batch training tiếp theo**. Trên pool đã đo, cả bốn arm có recoverable Rec75 = 0; Rec50 chỉ tối đa khoảng **0,092 pp**.

Nhưng chưa bác được collisions lúc train. [Replay](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/round1_raw_replay.py:365>) ghép decoded boxes theo polygon-IoU, đúng class; không dùng eligibility A2, TAL alignment hoặc lịch sử assignment. YOLO26 thực tế chạy **top-7 → conflict resolution → giữ top-1**, khác phép independent-top1 trong replay.

Các caveat cần sửa trước batch:

- “Raw” vẫn qua **confidence ≥0,001, top-1500/ảnh và argmax class**. Parity kiểm production pipeline riêng, không chứng nhận toàn bộ raw diagnostics.
- Solver dùng `10+IoU`, **không bảo đảm maximum-cardinality**. Tôi chạy phản ví dụ: trả 44 cặp dù ghép được 45. Đổi sang cardinality chính xác rồi tối ưu quality.
- Bootstrap được định nghĩa nhưng **không gọi**. Cần đối chiếu **12.037 GT với 12.003** trong protocol; ảnh không còn prediction còn bị bỏ khỏi mẫu số ownership.
- ProbIoU tự viết khác cách đặt epsilon upstream; cần parity trực tiếp với hàm thư viện.

**Narrow metric-target thesis: KILL theo gate hiện tại.** Exact−ProbIoU chỉ **+0,231/−0,026/+0,212/+0,170 pp**; quá xa +2 pp. Điều này không bác lợi ích của geometry loss khác trong quá trình tối ưu.

**2. Ba finding thực sự nói gì**

Tính lại từ [JSON](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/q1-obs-erf/round1_results/ROUND1_RAW_REPLAY_DIAG.json):

| Arm | ProbIoU-oracle − original AP |
|---|---:|
| C0 | +6,248 pp |
| C1 | +7,601 pp |
| H2 | +6,981 pp |
| H3 | +5,332 pp |

Đây là **headroom khi thay score bằng thông tin GT**, gồm phân biệt foreground/background và xếp hạng localization. Chưa phải phép đo calibration chuẩn, gain học được hay “trần hình học” toán học: oracle này thậm chí làm AP_m của C0 giảm.

H3 có exact-oracle **0,17890**, thấp hơn C0/H2; gap **5,502 pp**, so với H2 **7,193 pp**. Đúng về số học, nhưng **“thuần túy vì sửa mis-ranking” chưa được chứng minh**: H3 đổi cả box, angle và score; khởi tạo giữa arm cũng chưa bảo đảm giống nhau.

H2 có tín hiệu `vt` đáng giữ: exact-oracle AP_vt **0,09201**, hơn C1 **1,344 pp**, C0 **1,792 pp**; Rec50 và mean-best-IoU cũng tốt hơn. Tuy nhiên Rec75_vt chỉ hơn C0 **3 GT: 342 so với 339**. Đây là tín hiệu một checkpoint, chưa phải ưu thế tái lập; **Sδ chưa chạy, không tự thừa hưởng kết quả H2**.

Teacher `vt` gần hòa: không đủ cơ sở distill geometry đại trà. H2 vẫn có **27,77% GT** mà best-o2m hơn best-o2o >0,05, nên transfer có gate còn khả thi. Nhưng phép đo chọn **best box độc lập mỗi GT**, chưa chứng minh teacher đúng ownership hoặc confidence đáng tin. Tạm bỏ KD khỏi batch chính.

**3. Vì sao TAL có quality target mà vẫn mất AP?**

[Upstream 8.4.174](https://github.com/ultralytics/ultralytics/blob/v8.4.174/ultralytics/utils/loss.py#L1121) chia tổng BCE bằng `max(sum(target_scores),1)`.

Với một positive cuối cùng, target gần quality khi alignment đủ lớn so với epsilon. **H2 dùng similarity riêng, không còn ProbIoU target.** Những box tốt nhưng không được chọn vẫn nhận target zero: score học cả **ownership** lẫn quality.

Giả thuyết kiểm được: sparse positives, quality mass thấp và negative gradients khiến score không sắp đúng box tốt. **13.125 là số vị trí/ảnh**, không phải 13.124 negatives/GT; o2m cũng không bảo đảm đúng 10× positives. Score thấp đồng loạt chưa làm giảm AP; phải sai thứ tự hoặc mất qua cutoff.

**4. Batch L4 khóa trước [design]**

**8 arm × seeds 17/29/43 × 24 epoch = 24 run**, COCO-init, A2, recipe chung, val-only:

| Arm | Vai trò |
|---|---|
| C0, C1 | Hai baseline |
| H2Q | H2 sửa quadrature |
| S | Sδ với Gaussian approximation, δ=1 pixel; giữ L1/angle |
| C1+R, S+R | Factorial geometry × cân bằng BCE |
| S+V | VFL chuẩn: α=0,75, γ=2 |
| S+G | Đối chứng độ lớn gradient |

**R:** chỉ nhân BCE của target-zero bằng **0,1**; giữ positives, targets, denominator và assignment. **G:** nhân toàn BCE bằng scalar detached để khớp norm gradient classifier của R trên cùng batch, giữ tỷ lệ positive/negative.

S dùng cross-bandwidth **0,408248 pixel**, thay similarity trong TAL/regression. Seed trước constructor; hash initial weights. Quadrature phải đạt sai số ≤10⁻⁴; log positive count, quality mass, gradient ±, duplicates theo size/class.

**Chi phí [ước lượng]:** 24×2,6 ≈ **62,4 CU**, dựa timing Round-1 và giả định 3,25 CU/giờ. Khóa trần **72 CU training +4 CU preflight**, còn **117 CU**. Profile trước; vượt dự toán thì dừng batch.

**Go/Kill [design]:**

- S+R vượt C0/C1 ≥**0,50 pp AP và AP_vt**, mỗi seed dương; scene-bootstrap CI dương; AP75 giảm ≤0,20 pp.
- R vượt S+G ≥**0,20 pp AP**; score-swap giữ nguyên pool S tăng ≥**1 pp AP**. Không đạt: chưa xác nhận cơ chế ranking.
- S+R phải hơn C1+R ≥**0,50 pp AP_vt**; không đạt thì bỏ Sδ khỏi contribution.
- VFL thắng: nhận kết quả, không gọi loss có sẵn là novelty.

**Đã kiểm nguồn, số liệu và suy luận; chưa xác nhận nhân quả hoặc band Q1.**