## 1. Chẩn đoán sức mạnh hiện tại (Honest Q1 Readiness Audit)

**Chưa đủ cơ sở gọi hướng hiện tại “đủ Q1”. Sửa bốn nhóm lỗi rồi chạy 24 epoch mới tạo một phép thử đáng tin hơn; chưa tạo ra contribution mạnh hơn.** C-19 vẫn đúng: không dataset count, module hay công thức nào bảo đảm acceptance. [Ledger:32](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/notes/claims-ledger.md:32>)

Điểm cần sửa ngay trong cách diễn đạt: **chưa có kết quả H2+H3**. Code chỉ hỗ trợ năm arm riêng biệt, không có combo. Các mức tăng thuộc **H2 riêng** hoặc **H3 riêng**. [round1_train.py:368](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/round1_train.py:368>)

Tôi tính lại trực tiếp từ JSON; đơn vị là **percentage points**, endpoint `e2e`:

| Arm | ΔAP/C0 | ΔAP/C1_floor | ΔAP_vt/C1_floor | ΔAP75/C1_floor |
|---|---:|---:|---:|---:|
| H2 | +0,729 | +0,420 | +0,447 | +0,049 |
| H3 | +0,705 | +0,397 | **−0,064** | **−0,352** |

Nguồn: [ROUND1_L4_SUMMARY.json:43](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/q1-obs-erf/round1_results/ROUND1_L4_SUMMARY.json:43>).

Đây là **one-seed, 12-epoch exploratory signals**. Chưa chứng minh replication, convergence, synergy hoặc superiority so với floor. Theo bốn trục của `research-assess`: **A—novelty chưa xác lập; B—bài toán có giá trị; C—bằng chứng còn yếu; D—cơ chế mới là giả thuyết.**

Ba lý do lớn nhất khiến reviewer Reject/Major Revision:

1. **“Two glued heuristics” có cơ sở.** H2 thay geometric similarity trong regression/TAL; H3 chọn confidence peaks rồi khớp raw `ltrb` và angle. Chúng chưa chia sẻ GT ownership, geometric target hoặc nguyên tắc truyền giám sát. Combo thắng cũng chưa chứng minh một unified theory. [round1_train.py:174](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/round1_train.py:174>)

2. **Formulation được đặt tên mạnh hơn điều nó bảo đảm.** `sigma_obs_px=0.35` chưa đo observability; bandwidth phụ thuộc GT làm toàn hàm không symmetric. CPU tôi chạy lại cho similarity **0,608117/0,595874** khi hoán prediction/GT. Sửa quadrature không sửa vấn đề này. [round1_train.py:119](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/round1_train.py:119>)

3. **Lợi ích ngoài sửa một dòng chưa chắc tồn tại.** H2 chỉ hơn floor 0,420 pp; H3 còn thua AP_vt/AP75. Khởi tạo chung chưa được bảo đảm vì seed truyền sau constructor. Không có training variance để đánh giá những chênh lệch này. [round1_train.py:421](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/round1_train.py:421>)

[TGRS](https://www.grss-ieee.org/publications/transactions-on-geoscience-remote-sensing/) yêu cầu methodological advancement có ý nghĩa và thực nghiệm mô tả đầy đủ. Tăng số epoch không tự đáp ứng hai yêu cầu đó.

## 2. Khoảng trống bắt buộc phải lấp (Non-Negotiable Gaps)

**(a) Lý thuyết & công thức**

Cần định nghĩa rõ similarity đo **rectangle geometry**, pixel integration hay annotation uncertainty. Ba thứ không đồng nhất. Kiểm identity, stationarity, symmetry, đổi đơn vị, equivalent OBB representations, non-overlap và sai số tích phân.

CPU tái hiện ở hộp `4×24` khớp GT: `m=8` cho gradient cạnh dài **0,003033/pixel**; `m=32` giảm xuống khoảng **10⁻⁸** trong ca này. Đây là sửa numerical bias, không phải novelty.

**(b) Thực nghiệm & đối chứng**

Bắt buộc có:

- Factorial H2/H3, C0 và C1; tách **routing** khỏi **quality target/normalization**; matched-gradient control cho KD.
- Consistent Gaussian, direct rotated-IoU/PIoU, angle-loss control; kiểm bandwidth bằng grid nhỏ khóa trước.
- Ít nhất ba paired seeds mới cho kết luận chính; horizon theo learning curves, không mặc định 24 epoch là convergence; uncertainty theo scene và seed.
- SODA-A sau audit nguồn/overlap; RTMDet-R để kiểm geometric-loss portability. Muốn khái quát **toàn pipeline NMS-free**, cần thêm detector one-to-one; RTMDet-R riêng chỉ kiểm phần geometry.
- Latency batch=1, cùng input/backend, gồm postprocessing; FLOPs tại đúng resolution. `+0 inference FLOPs` không có nghĩa training miễn phí.

Test woX đã được dùng ngày 07/11; không thể gọi lại là untouched holdout. Không gộp seed cũ vì R0 thất bại. [log.md:23](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/2026-11-07-c11x-seeds1to5/log.md:23>)

**(c) Bằng chứng cơ chế**

Tổ chức bài quanh ba câu hỏi: **metric chọn sai candidate nào; GT mất ownership ở đâu; teacher truyền được thông tin gì ngoài tăng gradient?**

Đo assignment inversions, quality mass, background gradient, distinct-GT recall@0.50/0.75, duplicates và teacher–student geometric quality. Phân tầng size **đồng thời** kiểm aspect ratio/density. Hình chính nên nối failure → intervention → recovery trên cùng GT; correlation đẹp chưa phải causal evidence.

## 3. ĐỘT PHÁ THỰC SỰ (Concrete Q1 Breakthroughs)

**Chưa có breakthrough được chứng minh. Tôi đề xuất hai ứng viên có phép bác cụ thể.**

Trước hết, hai “ceiling” cần diễn giải lại:

- **+6,954 pp** là GT-assisted reranking của S1 continuation baseline, sau `model.predict()` đã selection/cap; không phải gain học được của Round-1. [S1 verdict:5](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/q1-obs-erf/s1_results/CODEX_S1_STAGE2_VERDICT.md:5>)
- **+26,266 pp** là joint geometry counterfactual trên 256 ảnh, parity còn ImportError. Angle-only chỉ **+0,683 pp**, sửa center+size **+17,177 pp**. Chúng không cộng thành error budget và không chứng minh angle là nút thắt chính. [S0_PART2.json:253](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/q1-obs-erf/s0_results/S0_PART2.json:253>), [parity:663](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/q1-obs-erf/s0_results/S0_PART2.json:663>)

H2/H3 đã tác động box/score/ownership; điều còn thiếu là đo **chúng khép phần gap nào**.

**Ứng viên 1 — Pixel-footprint support và GT-owned geometric transfer**

Thay bandwidth theo GT bằng footprint chung, xác định từ grid ảnh nguồn và biến đổi augmentation. Với \(U_\delta\) là normalized pixel-footprint kernel:

\[
\phi_B=\mathbf1_B*U_\delta,\qquad
S_\delta(P,G)=
\frac{\langle\phi_P,\phi_G\rangle}
{\|\phi_P\|^2+\|\phi_G\|^2-\langle\phi_P,\phi_G\rangle}.
\qquad[\mathrm{design}]
\]

Kernel chung cho symmetry và identity; khi footprint co về zero, similarity tiến tới polygon IoU. **Điều này không bảo đảm AP hoặc global convergence.**

Nếu dùng Gaussian moment approximation để tái sử dụng code hiện tại:

\[
\operatorname{Var}(U_\delta)=\delta^2/12,\qquad
\sigma_{\text{cross}}=\delta/\sqrt6.
\qquad[\mathrm{derived}]
\]

Với pixel đơn vị: field SD **0,288675**, cross-kernel SD **0,408248**. Đây là suy ra dưới approximation; **không chứng minh label noise**, cũng không biện hộ ngược cho 0,35. Rotation/anisotropic resize phải biến đổi footprint tương ứng.

Code change: bỏ `3×3 peaks`; tại mỗi o2o positive, chọn teacher **cùng GT, đúng class**, decode hai box về cùng tọa độ; thay raw `ltrb`/angle KD bằng support discrepancy. Matching/score dùng polygon quality, regression dùng phiên bản smoothed của cùng support. Chỉ transfer khi teacher tốt hơn student theo GT; giữ supervised loss.

**CPU đã chạy:** uniform-footprint identity **1**, finite-difference gradient tại GT dưới **2×10⁻¹⁰**, swap error và đổi đơn vị bằng **0** trong các ca axis-aligned đã thử. Nhưng box xa nhau có overlap-gradient **0**; phải giữ center loss. Gaussian approximation cho square lệch 45° similarity **0,87435**, trong khi polygon IoU **0,70711**: vẫn là surrogate.

**Go/Kill [design]:** thắng C1 ít nhất **+0,50 pp AP và AP_vt**; transfer thêm **≥0,20 pp AP** trên support-only, thắng matched-gradient control. Không đạt thì bỏ transfer hoặc formulation; không cứu bằng đổi tên “observability”.

**Ứng viên 2 — Sửa exclusive ownership bằng augmenting-path matching**

Đặt câu hỏi mạnh hơn “score có calibrated không”: **đã có đủ box tốt nhưng local top-1/conflict resolution làm mất GT nào?**

Xây graph GT–candidate. Với tập GT \(J\), nếu neighborhood \(N(J)\) nhỏ hơn \(J\), số GT không thể ghép ít nhất:

\[
\max(0,|J|-|N(J)|).
\qquad[\mathrm{derived}]
\]

Đây là counting bound về matching, **không nói gì về AP hay khả năng học**.

Code change: giữ candidate eligibility A2, giải matching trên từng connected component—maximum cardinality rồi maximum quality—thay independent top-1 và conflict-drop. Supervise class ở representative duy nhất; dùng decoded geometry để hồi quy. Không thêm inference module.

**CPU:** quality matrix

\[
Q=\begin{bmatrix}0.90&0.80&0\\0.89&0&0.70\end{bmatrix}
\qquad[\mathrm{design:\ synthetic\ example}]
\]

Independent top-1 tranh candidate đầu, giữ một GT; matching chọn GT1→candidate2, GT2→candidate1, giữ **hai GT tại IoU≥0,75**. Ngược lại, hai GT chỉ có một candidate thì matching không cứu được. Ép cardinality còn có thể thêm low-quality positives.

**Go/Kill [design]:** replay phải thấy **≥2 pp distinct-GT recall@0.75** có thể cứu bằng đổi ownership. Sau training, cần vượt C1 và greedy collision repair trên AP/AP_vt; nếu greedy sửa hết, không xây flagship quanh optimal matching.

**Prior art thực sự chiếm phần nào?**

| Prior | Phần đã có; khoảng khác biệt còn phải chứng minh |
|---|---|
| ProbIoU/KLD | Gaussian geometry đã có; rectangular occupancy khác moment representation, nhưng khác representation chưa đủ novelty. |
| SGKLD | Super-Gaussian đã giữ orientation của square-like boxes. “Sửa Gaussian mất góc” không thể là claim mới. Đã kiểm phương trình và bảng trong [YOLO-UAVShip §3.3.3](https://www.mdpi.com/2072-4292/17/17/3119); chưa audit toàn văn bản SGKLD gốc. |
| YOLOv10 | [§3.1](https://arxiv.org/html/2405.14458v1) đã có consistent dual assignments; delta phải nằm ở geometric transfer hoặc failure do cạnh tranh nhiều GT. |
| Rank-DETR | [§3.3 và ablations](https://arxiv.org/html/2310.08854v2) đã có quality-aware loss/matching. Thêm IoU target riêng không mới. |
| NWD-RKA/DCFL | [NWD-RKA](https://arxiv.org/abs/2206.13996) đã kết hợp similarity và ranking assignment; [DCFL §V](https://arxiv.org/html/2412.11582v1) đã xử lý sample bias. Đã đọc DCFL method+bảng; NWD-RKA mới abstract. |
| ETD-Det | **Chưa truy cập được method đủ để loại trừ overlap.** Không thể trung thực khẳng định “ETD-Det chưa làm”. |

Hungarian/augmenting paths cũng là thuật toán có sẵn. Breakthrough khả dĩ nằm ở **failure có tính khái quát được nhận dạng và sửa có đối chứng**, không ở việc đổi tên solver.

## 4. Bản đồ nâng cấp trong ngân sách `194.42 CU`

**Path 1 — ưu tiên:** unified geometric supervision; giữ H3 chỉ khi contribution bổ sung đứng vững.

**Path 2 — ceiling có thể cao hơn:** exclusive ownership, chỉ mở khi replay chứng minh nhiều recoverable collisions. Hiện chưa đủ bằng chứng xếp nó cao hơn Path 1.

Hai path dùng **một ngân sách**, chọn theo gate:

| Hạng mục | Trần CU |
|---|---:|
| Raw replay, numerical/profile preflight | 4,00 |
| Screening, khoảng 12 run × 24 epoch | 31,20 |
| Mechanism controls và thử formulation mới | 31,20 |
| C0/C1/winner, ba fresh seeds, horizon dài | 66,00 |
| Dataset độc lập và detector portability | 39,00 |
| Final evaluation, bootstrap, latency | 6,00 |
| Dự phòng | 17,02 |
| **Tổng** | **194,42** |

**[Ước lượng]** Ngoại suy timing Round-1 cho **0,704–0,763 giờ/run 24 epoch**; với giả định cũ **3,25 CU/giờ**, khoảng 2,3–2,5 CU, dự toán 2,6. Quadrature mới và transfer chưa profile; đây là spending caps, không bảo đảm đủ full TGRS validation.

Stop-gates: numerical failure → không train; screening thất bại → không mở P2/transfer; gain biến mất khi hội tụ → bỏ superiority claim; transfer hết ngân sách trước đủ bằng chứng → hoãn nộp.

## 5. Kết luận dứt khoát cho chủ dự án

**Một thí nghiệm tiếp theo trên L4: `Round-1 raw-pool counterfactual replay`, không train.**

Dùng bốn checkpoint **C0/C1/H2/H3**, toàn bộ 936 val images, đúng GT/ignore. Decode trước `head.postprocess()`, rồi trên cùng pool:

1. Kiểm production parity ≤**10⁻⁴ AP**.
2. So original score, ProbIoU-oracle và exact-polygon-IoU oracle.
3. Đo distinct-GT matching recall@0.50/0.75, collision repair và teacher quality theo size/aspect/density/stride.

Giữ gate metric-target đã ghi: exact−ProbIoU **≥2 pp AP, ≥1 pp AP_vt**, scene-bootstrap CI dương. [S1 verdict:35](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/q1-obs-erf/s1_results/CODEX_S1_STAGE2_VERDICT.md:35>)

**Khóa thesis sau intervention**, khi ba fresh seeds ở horizon đủ dài đều dương, mean vượt C0/C1 **≥0,50 pp AP/AP_vt**, AP75 giảm không quá **0,20 pp**, cơ chế dự đoán được nhóm được cứu và transfer lặp lại. Đây là cổng nội bộ, không phải bảo đảm Q1.

Tôi khuyến nghị tiếp tục điều tra, chưa khóa “H2+H3” làm thesis. **Đã kiểm nguồn, số liệu, suy luận, phản biện độc lập và CPU sanity checks; chưa xác nhận nhân quả trên detector hoặc novelty toàn lĩnh vực.**