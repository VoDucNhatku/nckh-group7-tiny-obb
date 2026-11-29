**C: DUAL_DIAGNOSTIC_FIRST_THEN_LOCK.** Chưa mở batch 24 epoch. Replay bác giải thích “chỉ calibration”; chưa chứng minh incompatibility cố hữu, cũng chưa xác lập novelty cho hướng ranking.

**1. Localization degradation: điều gì thực sự đã được chứng minh?**

Oracle AP hụt baseline **1,068 / 2,466 / 1,273 pp** với ERF/floor/angle3. Nhưng **oracle hiện tại không đo box-pool thuần túy**. [Replay:L185](</C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/s1_o2o_replay_diag.py:185>) gọi `model.predict()`: prediction đã qua score-based top-k/cap của [head.postprocess()](https://github.com/ultralytics/ultralytics/blob/v8.4.174/ultralytics/nn/modules/head.py#L249). Oracle chỉ đổi điểm của detection còn lại, giữ predicted class và dùng confidence phá hòa. Vì vậy residual có thể gồm **geometry, coverage, classification và selection**. Parity hoàn hảo xác nhận pipeline gốc, không xác nhận tiền đề “score-independent pool”.

`nms` trong S1 dùng **o2m khác tham số**, không phải thêm NMS vào o2o. O2m có nhiều positives và cập nhật backbone; o2o nhận feature detach, cuối cùng giữ một positive/GT. Đổi objective có thể giúp dense regression nhưng làm o2o khó theo kịp feature/assignment đang dịch chuyển. **O2m cũng chịu đổi loss và optimizer restart**; nói nó “NO shock” là không đúng.

Kept fraction thấp chỉ chứng minh nhiều hộp cùng class bị suppress tại IoU 0,7 hơn: duplicate, hộp phình và vật thật sát nhau đều phù hợp. Đây còn là trung bình theo ảnh. NMS chỉ cứu **0,037 pp ERF; 0,088 pp floor**, nên suppress thêm nhiều hộp chưa giải thích được AP crash.

“9× effective step” quá mạnh: đó là **9× loss coefficient**, chưa phải parameter update; còn normalization, momentum, gradient clipping và gradient magnitude. Baseline tăng **0,293 pp** so với anchor, nên “pretrained equilibrium” chưa được chứng minh. [Script:L268](</C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/smoke_s1_train_v2.py:268>) còn bật lại warmup; upstream mặc định `warmup_bias_lr=0.1`, không phải `lr0=0.002`.

Mismatch assignment–regression tồn tại: patch chỉ thay `uloss.probiou` trong regression; TAL giữ ProbIoU zero-floor. Nhưng **angle3 cũng hỏng dù không đổi overlap**. Ngoài ra floor giống baseline tại stride 8; chỉ đổi covariance floor pixel từ **2,56/10,24 về 0,64** tại stride 16/32. Chưa thể quy crash cho một bất tương thích tiny–o2o duy nhất.

Có thêm bằng chứng mới từ CPU probe trực tiếp hàm ERF: prediction khớp GT **4×4 px**, stride 8, vẫn có similarity **0,52381**, gradient width/height **−0,13190**, tức loss đẩy hộp nở khỏi nghiệm đúng. Quadrature 64 vẫn giữ dấu. Đây là **synthetic bias**, chưa phải nguyên nhân AP đã xác nhận; train lâu không tự sửa objective lệch.

**2. ERF chưa đáng đầu tư lớn; ranking chưa thành thesis**

Theo [S1 JSON](</C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/q1-obs-erf/s1_results/S1_SEED4_FULL_RESULTS.json:25>), ERF−floor o2m chỉ **0,003294 pp AP**, thua **0,02069 pp AP_vt** và **0,30737 pp AP75**. Train mới từ COCO initialization chung có thể đổi kết quả; hiện không có căn cứ dự báo một khoảng cách đáng kể với floor, SGKLD hoặc ETD-Det. **Dừng ERF như primary thesis**, giữ làm control. Bốn epoch chưa đủ kết luận dead-end; null result cũng không phải lý do cấp thêm GPU vô hạn.

Ranking đáng điều tra vì baseline tăng **6,954 pp AP / 4,697 pp AP_vt / 8,386 pp AP75** mà giữ box. Nhưng đó là **GT-assisted reranking**, không phải gain có thể học được. Baseline này là **blind_C2 sau continuation**; anchor `c11_A2_s4` có oracle **0,21048**, không phải 0,21508.

[S0](</C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/q1-obs-erf/s0_results/S0_PART2.json:253>) chỉ dùng 256 ảnh và parity báo ImportError. **26,266 pp joint_geom** và **6,070 pp rerank** của A2 không cộng được thành error budget.

Thêm IoU branch/QFL/VFL chưa tạo delta. Tôi đã kiểm code VFL: IoU-aware classification đã có. GWD/KLD là geometric losses; không nên đánh đồng chúng với quality calibration.

TAL cũng không đơn giản đặt `target_scores=cls*iou`. [Code:L169](https://github.com/ultralytics/ultralytics/blob/v8.4.174/ultralytics/utils/tal.py#L169) chuẩn hóa alignment `score**0.5 * ProbIoU**6`; với một positive và epsilon không chi phối, target gần **ProbIoU**, không phải polygon IoU.

Phản ví dụ **[derived]**: square đồng tâm lệch 45° có cùng Gaussian covariance nhưng polygon IoU khoảng **0,7071**. Điều này chứng minh mất thông tin hình học, **không chứng minh failure riêng của tiny objects**.

Candidate bottleneck cần kiểm là: **surrogate-quality ordering kết hợp score-dependent assignment/ownership có làm sai thứ tự tăng riêng ở tiny, sau khi khống chế aspect ratio/density không?** Detach có khuếch đại nó không? ProbIoU zero-floor gần scale-invariant; “tiny score collapse” chưa tự suy ra. Rank-DETR/AQE và các đối thủ nêu trên chưa được đọc lại đầy đủ method+bảng trong lượt này: **novelty chưa xác lập**.

**3. Đúng hai thí nghiệm, theo chi phí tăng dần**

**E1 — Không train: tách selection khỏi geometry và target quality.** Sửa `extract_o2o_pool()` lấy raw `one2one` từ forward, decode trước `head.postprocess()`; cache boxes/scores/stride. Giữ production pool để kiểm parity. Dùng GT/ignore từ evaluator, thay loader riêng đang bỏ difficulty. Khóa manifest **936 ảnh/12.003 GT**, chỉ val.

- Đo distinct-GT matching recall tại IoU 0,50/0,75, class-aware/class-agnostic, chia size/stride.
- Replay ProbIoU-oracle và exact-IoU-oracle trên **cùng pool**; ghi assignment inversion và target gần zero.
- Gates **[design]**: parity ≤**0,0001 AP**. GO cho *metric-target thesis* nếu exact−ProbIoU oracle ≥**2 pp AP**, ≥**1 pp AP_vt**, scene-bootstrap CI dương. Không đạt: dừng thesis hẹp này. Raw ERF coverage hụt ≥**2 pp recall@0,75** mới củng cố localization degradation ngoài production selection.

**E2 — Chỉ khi E1 còn chỉ ra geometry degradation: ba run bốn epoch.** Baseline/floor/ERF từ cùng anchor, batches/A2 và weights **0,1/0,9**. Trong `recipe.update()`, đặt `lr0=0.0002, warmup_bias_lr=0.0`; giữ phần còn lại. Log LR thực, update/weight norm từng head, ownership và box size; chấm epoch 0/1/4. So paired với S1 hiện có. Đây kiểm **gói protocol**, chưa tách LR khỏi warmup.

Gates **[design]**: rescue nếu đóng ≥**80%** deficit ERF–baseline cũ, residual AP và AP_vt đều ≤**0,002**. Thất bại **không chứng minh incompatibility**, nhưng không cấp thêm 24 epoch. Chỉ mở lại ERF nếu hơn floor ≥**0,005 AP**, ≥**0,005 AP_vt**, AP75 không giảm; qua gate vẫn cần xác nhận nhiều seed.

Chi phí **[ước lượng]**: E1 **0,5–1 giờ runtime**; E2 **1,1–1,4 giờ**, dựa trên S1 khoảng 1.150–1.200 giây train + 100 giây eval/run. Với khoảng tham khảo A100 **5,4–15 CU/giờ** trong repo: **3–15 CU** và **6–21 CU**; dùng burn rate thực tế để chốt.

**4. Verdict C:** residual **1,068 pp** bác “chỉ calibration”; ERF−floor **0,003294 pp** chưa đáng full training; oracle gap **6,954 pp** đáng chẩn đoán nhưng chưa đủ khóa thesis mới. Đã kiểm nguồn, suy luận tĩnh và CPU probe; chưa xác nhận nhân quả detector hoặc novelty toàn lĩnh vực.