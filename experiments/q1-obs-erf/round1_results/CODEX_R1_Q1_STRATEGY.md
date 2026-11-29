**Có một câu chuyện nghiên cứu đáng theo đuổi; chưa đủ bằng chứng để gọi “đủ Q1”.** Tôi đã kiểm nguồn nội bộ, kiểm suy luận và chạy probe CPU. Prior-art dưới đây được đối chiếu qua blueprint, chưa phải audit lại toàn văn.

**1. Giữ geometry–assignment làm luận đề chính; H3 là nhánh có điều kiện.**

Luận đề nên là: *rectangular-support supervision nhất quán cải thiện tiny-OBB dưới polygon-IoU evaluation; sparse transfer có thể bổ sung cho nhánh NMS-free.*

[Round-1](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/q1-obs-erf/round1_results/ROUND1_L4_SUMMARY.json>) hỗ trợ điều tra, chưa chứng minh chuỗi nhân quả:

- **H1:** e2e AP_vt **+1,323 pp**, AP75 **+0,828 pp**, nhưng nms AP75 **−0,225 pp**. Localization chưa cải thiện đồng đều.
- **H2:** hơn H1 **+0,601 pp AP**, nhưng đổi cả positives và `target_scores`; gain có thể đến từ quality-target scaling. H2 chỉ hơn H3 **0,023 pp**: thứ hạng chưa chắc chắn.
- **H3:** gap thành **+0,042 pp**, nhưng C1 cũng đạt **+0,276 pp**. Đổi dấu gap chưa chứng minh distillation giải quyết sparse supervision; local maxima không bảo đảm một peak/GT.

[Code](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/round1_train.py:89>) còn bác tên “exact symmetric”:

- Cross-energy dùng quadrature **8×8**. Probe order=64 với hai hộp `(0,0,4,4,0)`, `(1,0,8,4,0)` cho **0,60812/0,59587** khi đổi pred/GT: bandwidth phụ thuộc GT.
- Trọng số pyramid H3 bị triệt tiêu khi chuẩn hóa từng level; angle loss bằng 0 tại lệch **90°**, dù không hoán w/h.

Trước xác nhận, sửa hoặc đổi tên formulation; kiểm stationarity, gradient, đơn vị, representation invariance và sai số quadrature. `sigma_obs_px=0,35` hiện là hyperparameter, chưa phải observability đo được.

Reviewer sẽ hỏi delta so với **ProbIoU/KLD/NWD-RKA** về surrogate/assignment; **YOLOv10** về consistent dual assignments; **Rank-DETR** về quality ranking; **YOLO26** về progressive `E2ELoss`. **SGKLD/ETD-Det cần đọc method+bảng trước khi kết luận khác biệt.** PIoU/direct rotated-IoU và Gaussian nhất quán trong cả TAL/loss là đối chứng mạnh bắt buộc.

Phải chứng minh lợi ích ngoài smoothing, loss scaling và angle term có sẵn; lặp lại khi train hội tụ và trên detector khác. Log positive ownership, quality mass, raw distinct-GT recall@0.50/0.75 và duplicates để kiểm cơ chế. Không cần định lý bảo đảm AP.

Bố cục bài: failure được đo → formulation → TAL/loss interventions → replication/transfer → latency, giới hạn. Chỉ ghép H3 nếu có lợi ích bổ sung.

**2. TGRS phù hợp nhất, có điều kiện.**

JPRS phù hợp nếu đóng góp geometry/annotation mạnh; Pattern Recognition cần tính khái quát vượt một YOLO. GRSL hợp một kết quả hẹp; JSTARS hợp đóng góp ứng dụng. Quartile phải kiểm theo năm/category.

Gói bằng chứng tôi đề nghị cho TGRS, không phải quy định editorial:

- **AI-TOD-R full** để so bảng chuẩn; nếu chỉ woX, chạy lại baselines trên woX, không so trực tiếp với full.
- **SODA-A** cho tiny-OBB transfer; **DOTA-v1.5** bổ sung standard oriented benchmark. Audit parent-scene overlap vì AI-TOD-R chứa nguồn DOTA.
- Nếu giữ claim **UAV**, thêm DroneVehicle RGB với thống kê tiny. VisDrone HBB không tự trở thành benchmark OBB; bản OBB cần provenance/annotation được kiểm.

Baselines: **YOLO11-OBB, RTMDet-R, Oriented R-CNN + LSKNet hoặc PKINet, DCFL**; S2A-Net tham khảo. Ngoài bảng SOTA đúng protocol, tối thiểu tự chạy **RTMDet-R ± proposed loss** để kiểm portability.

**3. Phân bổ 194 CU theo cổng dừng.**

| Stage | Trần CU | Công việc |
|---|---:|---|
| A | 22 | Numerical preflight; screening 24 epoch |
| B | 30 | P3/P2 × baseline/winner |
| C | 122 | Ablations, hội tụ, transfer, evaluation |
| Dự phòng | 20 | Sai lệch tốc độ/lỗi môi trường |

Đây là **[ước lượng]**: ngoại suy `train_seconds×2 + eval_seconds` cho khoảng **0,70–0,76 giờ/run 24 epoch**. Với giả định **3,25 CU/giờ**, khoảng **2,4 CU/run**; phải thay bằng tốc độ trừ thực tế.

**A:** Có, nhưng gọi **screening**. Sau preflight, chạy C0/C1/H2/H3/H2+H3 seed=4; code hiện chưa hỗ trợ combo. Năm run khoảng **3,68 giờ**; thêm seed=5 cho **C0, C1, winner** thành **5,92 giờ**, chưa tính setup/combo overhead. Toàn bộ không nằm trong 10–13 CU.

H2 hiện chỉ hơn C1 **+0,420 pp AP/+0,447 pp AP_vt**, chưa qua gate **+0,5/+0,5 pp** trước đó; không âm thầm nới gate. Khóa protocol và version trước chạy; sửa thuật toán tạo version mới.

**B:** Dùng factorial **P3/P2 × C0/winner**, paired seeds, mục tiêu ba seed sau pilot chi phí. P2 thay cả candidate geometry và supervision density; chưa chứng minh “resolution bottleneck lifted”. Báo interaction, memory, latency và FLOPs mới. **+0 inference overhead** chỉ tính trong cùng architecture.

**C:** Bảng tối thiểu; grid là **[design]**, thay từng yếu tố:

| Nhóm | Cấu hình |
|---|---|
| Consistency | C0 / Loss-only / TAL-only / Both; tách ranking khỏi quality-target |
| Controls | Gaussian nhất quán; PIoU/direct rotated-IoU |
| Bandwidth | `kappa0={0,03;0,06;0,12}`; `sigma_obs_px={0;0,35;0,70}`; `w_fine={0;0,60;1}` |
| H3 | H2×H3 2×2; bỏ riêng cls/box/angle; dense thay peak |

Dành khoảng **35 CU ablation, 60 hội tụ, 20 transfer, 7 evaluation**. Khóa horizon sau pilot hội tụ; C0/C1/winner cần ba seed mới. Báo paired scene-cluster bootstrap CI của ΔAP/ΔAP_vt và biến thiên seed riêng; bootstrap không thay replication.

Đo batch=1, cùng input/backend/device, preprocessing/postprocessing, p50/p95. Ghi GFLOPs tại đúng input: recipe dùng **800**.

**Test woX đã được chấm ngày 07/11**, theo [log](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/2026-11-07-c11x-seeds1to5/log.md>). Final lock không biến nó thành untouched holdout; khai báo reuse và giữ test nguồn độc lập. Không gộp seed C11 cũ vì R0 không khớp. Nếu 194 CU không đủ hội tụ/transfer, thu hẹp claim hoặc hoãn nộp.

**4. Ba rủi ro có thể giết bài.**

1. **Gain là early convergence/selection noise:** kiểm learning curves, ba seed mới, C1 và CI trước mở rộng.
2. **Prior hoặc lỗi formulation giải thích hết novelty:** audit SGKLD/ETD-Det/PIoU, numerical stress-test và matched controls trước tốn CU.
3. **Khái quát giả do overlap/test reuse:** audit provenance, split theo parent scene, transfer độc lập; bỏ claim UAV nếu thiếu dữ liệu tương ứng.

Tra cứu web không chạy được vì công cụ yêu cầu phê duyệt trong phiên không cho phép; SGKLD/ETD-Det và quartile hiện hành chưa được xác minh trực tuyến.