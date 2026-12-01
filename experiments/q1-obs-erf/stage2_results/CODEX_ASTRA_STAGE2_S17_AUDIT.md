**NO-GO cho việc chạy tiếp nguyên batch 8 arm trên seeds 29/43.** Giữ H2Q làm ứng viên nghiên cứu; chưa nâng thành “đột phá Q1”. Pilot có tín hiệu đáng điều tra, nhưng **VFL bị triển khai sai gradient, quadrature của S không đạt bảo đảm đã ghi, và cơ chế thay đổi `nms` chưa được nhận dạng**.

Tôi đã đọc bốn file yêu cầu, đối chiếu lịch sử S0→R1-Replay, đọc upstream Ultralytics 8.4.174 và chạy các phép thử CPU trực tiếp trên code local. Checkpoint và `o2o_diag.jsonl` chưa đọc được: repo không chứa chúng, tìm qua connector Drive chưa thấy đúng thư mục.

**1. Protocol: metadata khớp; chưa đủ để chứng nhận toàn bộ thí nghiệm sạch.**

Trong [summary s17](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/q1-obs-erf/stage2_results/STAGE2_L4_SUMMARY_s17.json>):

| Kiểm tra | Kết quả |
|---|---|
| Đủ tám arm, seed=17, epochs=24, complete=true | PASS, 8/8 |
| `init_weights_sha256` giống nhau | PASS: `8b8a6757…c743a610` |
| `code_sha256` giống nhau | PASS: `f1fe8da7…e508c41` |
| Hash tính lại từ `stage2_train.py` local | Khớp hoàn toàn JSON |
| `protocol_sha256` khác giữa arm | Bình thường: protocol chứa tên/spec arm |

Các giới hạn quan trọng:

- Hash code **chỉ bao phủ một file**, không bao phủ `c11x_assign.py`, recipe, evaluator, dataset hoặc bản thư viện thực chạy.
- Hash weights được lấy **trước `model.train()`**, chưa chứng nhận state sau khi trainer dựng model theo số class của dataset. Cần hash tại thời điểm bắt đầu training.
- `complete=true` dựa vào callback đếm epoch; chưa đối chiếu `results.csv`, actual batch, OOM recovery, skipped optimizer steps và checkpoint.
- [Runner](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/run_stage2_l4.py:45>) chỉ kiểm `complete` và code hash khi skip; **không kiểm protocol hash hoặc checkpoint còn nguyên vẹn**.
- Không thấy đường đọc test để tính loss trong trainer. Nhưng `test_access=False` là metadata, **không phải bằng chứng chống leakage**; split, parent-scene overlap và mã trên Drive vẫn chưa audit.

Ba finding về implementation:

**P1 — `S_V` không phải standard VFL.** [Dòng 188](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/stage2_train.py:188>) dùng `pred_scores.detach().sigmoid()` để tính focal weight. [Implementation gốc VarifocalNet](https://raw.githubusercontent.com/hyz-xmaster/VarifocalNet/master/mmdet/models/losses/varifocal_loss.py) không detach: gradient phải đi qua cả BCE và focal weight.

Phép thử CPU với negative có logit=0: gradient hiện tại **0,093750**, VFL chuẩn **0,223715**. Vì vậy **không được kết luận “VFL chuẩn thất bại” từ S_V**.

**P1 — Bảo đảm quadrature của S bị phản ví dụ.** Self-test gốc PASS, nhưng thử trực tiếp [hàm similarity](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/stage2_train.py:73>) với hai hộp 32×64 px, lệch tâm 0,5 px và góc 0,2 rad:

| Đại lượng | m=24 | m=128 | m=256 |
|---|---:|---:|---:|
| S similarity | 0,82565361 | 0,82593900 | 0,82593894 |
| Gradient loss theo góc | 0,76192808 | 0,77245098 | 0,77245104 |

Sai số similarity **2,85×10⁻⁴**, vượt ngưỡng 10⁻⁴; sai số gradient khoảng **0,01052**. Cùng ca đó, H2Q hội tụ tốt hơn rõ rệt. Đây là **confound số học đã xác nhận**, chưa phải bằng chứng nó gây toàn bộ AP_m giảm.

**P2 — S_G chỉ match norm theo logits.** [Dòng 194–198](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/stage2_train.py:194>) khớp norm của `sigmoid(z)-target`, không khớp parameter gradients, gradient sau accumulation/clipping hoặc optimizer update. “Giữ 1:1” nghĩa là giữ **trọng số positive/negative bằng nhau**, không phải cân bằng số lượng hay norm hai nhóm.

**2. `nms` thay đổi không chứng minh gradient đi xuyên `detach`.**

Đường gọi local:

- `stage2_train.py` gọi `c11_pipeline.predict_and_eval`.
- `c11_pipeline.py` **không có trong repo local**.
- [c11x_pergt.py:211](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/c11x/c11x_pergt.py:211>) truyền `nms=False` cho e2e, `nms=None` cho nms, nhưng đây **không phải hàm evaluator Stage-2 đang gọi**.

Đối chiếu upstream 8.4.174: [`BasePredictor`](https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.174/ultralytics/engine/predictor.py) đặt `end2end=self.args.nms is False`; [`Detect.forward`](https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.174/ultralytics/nn/modules/head.py) chọn branch theo cờ này. Với mapping local đó:

| Tham số predict | Branch | Xử lý |
|---|---|---|
| `nms=False` | o2o | e2e postprocess |
| `nms=None` | o2m | NMS |

**Kết luận có điều kiện:** nếu `c11_pipeline.py` dùng cùng mapping, cột `nms` là **o2m+NMS**, không phải o2o+NMS. Chênh lệch hai cột không cô lập tác dụng NMS. Cần kiểm source và runtime hooks trên Drive để chốt provenance của chính summary.

`detach` chỉ cắt đường backward trực tiếp từ o2o vào backbone. [`BaseTrainer.optimizer_step`](https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.174/ultralytics/engine/trainer.py) unscale rồi clip **toàn bộ model**:

\[
c=\min\!\left(1,\frac{10}{\sqrt{\|g_{\mathrm{backbone+o2m}}\|^2+\|g_{\mathrm{o2o}}\|^2}}\right).
\tag{derived}
\]

Vì vậy thay o2o gradient có thể thay hệ số clip áp lên backbone/o2m. Tôi kiểm bằng toy CPU: giữ gradient branch thứ nhất bằng 8, giảm branch thứ hai từ 12 xuống 1,2; gradient branch thứ nhất sau clipping tăng từ **5,547 lên 8**.

**Phép suy ra này không nói coupling đã chi phối pilot.** Phản ví dụ: nếu tổng norm luôn dưới 10, clipping không tạo coupling này. AMP cũng không tự gây coupling khi scale/unscale hữu hạn; nhưng overflow ở một branch có thể khiến **cả optimizer step bị bỏ qua**. Phải đo clipping và skipped steps, không chọn một trong hai làm lời giải thích mặc định.

**3. Các gate: e2e thất bại; vài ngưỡng nms đạt nhưng không cứu primary endpoint.**

Tính trực tiếp từ số đầy đủ trong JSON; đơn vị **pp**, làm tròn sáu chữ số thập phân. Mỗi hàng là arm trước trừ arm sau.

| So sánh | e2e ΔAP | e2e ΔAP_vt | e2e ΔAP75 | nms ΔAP | nms ΔAP_vt | nms ΔAP75 |
|---|---:|---:|---:|---:|---:|---:|
| S_R − C0 | −2,006265 | +1,032306 | −0,237623 | +0,824136 | +0,796302 | +0,526587 |
| S_R − C1 | −1,539823 | +1,414616 | +1,079843 | +1,180186 | +1,655105 | +1,162903 |
| S_R − S_G | −2,303322 | +1,135554 | −0,264591 | +0,247813 | +0,715101 | +0,875625 |
| S_R − C1_R | −0,903283 | +0,140914 | +0,939818 | +0,378262 | −0,147490 | +1,250817 |
| S_V − S_R | −2,803774 | −2,215973 | −2,225145 | −1,558626 | −1,743062 | −1,888186 |

Theo [verdict khóa trước](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/experiments/q1-obs-erf/round1_results/CODEX_ASTRA_POST_REPLAY_VERDICT.md>):

- **Gate 1:** e2e **FAIL AP**, PASS ngưỡng AP_vt; còn vi phạm AP75 so C0: −0,237623 < −0,20 pp. Nms đạt các ngưỡng điểm của pilot. **Toàn gate chưa PASS**: thiếu seeds/CI; không được chuyển endpoint sau khi thấy kết quả.
- **Gate 2:** e2e **FAIL**; nms đạt phần ΔAP≥0,20. **Score-swap ≥1 pp chưa đo**, nên chưa xác nhận cơ chế ranking.
- **Gate 3:** **FAIL cả hai**. +0,140914 pp e2e không đạt +0,50; nms còn âm. S chưa có bằng chứng contribution riêng theo gate.
- **Gate 4:** S_V hiện tại thua S_R trên AP/AP_vt ở cả hai chế độ. **Kết luận về standard VFL chưa hợp lệ** vì bug detach.

**4. Năm tín hiệu nên được giải thích thế nào?**

**R làm hỏng e2e, nhưng chưa biết phần nào do duplicates.** Các mức −2,01/−1,10 pp trong câu hỏi dùng C0 làm mốc. Hiệu ứng can thiệp đúng cặp là:

| Can thiệp | e2e ΔAP | e2e ΔAP_vt | nms ΔAP | nms ΔAP_vt |
|---|---:|---:|---:|---:|
| S_R − S | −1,593380 | +0,491665 | +0,947949 | +0,039169 |
| C1_R − C1 | −0,636541 | +1,273702 | +0,801924 | +1,802594 |
| S_V − S | −4,397154 | −1,724308 | −0,610677 | −1,703893 |
| S_G − S | +0,709942 | −0,643890 | +0,700136 | −0,675932 |

R giảm **mọi target-zero class entry**, gồm far-background, near-GT duplicates và wrong-class entries; nó không biết negative nào cần giảm. Giảm far-background có thể giúp sparse positives, đồng thời giảm áp lực chọn một đại diện có thể làm duplicates sống sót. Đây là giả thuyết hợp lý, **chưa được chứng minh bằng AP tổng**.

Nếu nms là o2m+NMS, S_R đạt AP=0,146560 và AP75=0,066853 cho thấy **branch khác đã học khác**, không chứng minh o2o được NMS cứu. Global clipping/AMP là các đường coupling cần kiểm. Ngoài ra, thay classifier làm TAL chọn/đặt trọng số khác ở những bước sau, nên boxes o2o cũng có thể đổi dù chỉ sửa BCE.

**VFL và 783,4 giây:** ngoài bug gradient, positive VFL còn nhân thêm quality target, làm tín hiệu positive chất lượng thấp yếu hơn. Nhưng chưa biết đó là nguyên nhân chính. `eval_seconds` trong code đo **cả hai lượt predict+evaluate**, không phải latency riêng e2e. Nhiều prediction vượt cutoff có thể làm evaluator/NMS chậm; cần tách thời gian và đếm prediction, không gọi 783,4 giây là “inference collapse”.

**S_G là bằng chứng chống câu chuyện “chỉ cần giảm negatives”.** G giữ hướng gradient BCE tại logits, giảm độ lớn classification so với box/angle; kết quả AP tốt hơn S ở cả hai chế độ, trong khi AP_vt giảm. Điều này ủng hộ việc điều tra **loss balance và optimizer coupling**, chưa chứng minh gradient starvation của tiny.

Norm logits bằng nhau không bảo đảm norm parameters bằng nhau: toy Jacobian tôi kiểm cho hai gradient logit cùng norm **1,00499**, nhưng parameter gradients là **10,10 và 7,817**. G hiện tại là control hữu ích nhưng chưa cô lập hoàn toàn “magnitude versus direction”.

S_G có AP75 e2e tốt nhất, nhưng chỉ hơn C0 **0,026968 pp**; đừng biến thứ hạng nhỏ này thành kết luận mạnh. AP_vt của nó còn thấp hơn C0.

**H2Q là ứng viên mạnh nhất hiện tại, nhưng có trade-off thật.**

| So sánh | e2e ΔAP | e2e ΔAP_vt | nms ΔAP | nms ΔAP_vt |
|---|---:|---:|---:|---:|
| H2Q − C0 | +0,407713 | +1,271857 | +0,472799 | +0,799601 |
| H2Q − C1 | +0,874154 | +1,654167 | +0,828850 | +1,658404 |
| H2Q − S | +0,820598 | +0,731216 | +0,596613 | +0,042468 |

Code H2Q dùng bandwidth phụ thuộc GT scale, kết hợp fine/coarse 60/40 [cited: [stage2_train.py:159](<C:/Users/Asus/Downloads/New folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/stage2_train.py:159>)]. Giả thuyết hợp lý: coarse support giữ vùng có gradient hữu ích rộng hơn; fine support phục vụ refinement; bandwidth tăng theo kích thước cũng làm quadrature dễ hội tụ hơn.

Với S, bandwidth cố định 0,408 px trở nên tương đối rất hẹp khi hộp lớn lên. Nhưng **chưa được quy AP_m giảm −4,525894 pp hoàn toàn cho fixed bandwidth**: hiện còn confound quadrature, assignment, quality mass và gradient balance. H2Q hơn S **+4,563671 pp AP_m e2e**, song:

- H2Q chỉ giữ AP_m gần C0 ở **e2e**; nms AP_m thấp hơn C0 **3,269710 pp**.
- AP75 H2Q giảm **0,244602 pp e2e**, **0,490184 pp nms** so C0.
- H2Q chưa đạt +0,50 pp AP so C0 và không đạt guardrail AP75 nếu áp cùng tiêu chuẩn.

H2Q cũng **không phải similarity đối xứng toàn cục** vì bandwidth lấy theo GT. CPU probe đổi chỗ hộp 4×4 và 8×4 cho **0,598879 versus 0,584933**, vẫn khác ở m=128. Directional regression loss có thể hợp lệ; gọi nó “symmetric metric” thì sai.

**C1 đảo dấu chưa chứng minh crossing theo epoch.** R1 e2e C1−C0 là **+0,308477 pp**; Stage-2 là **−0,466441 pp**, AP75 **−1,317466 pp**. Nhưng R1 dùng seed=4, Stage-2 seed=17; R1 chưa đảm bảo init giống nhau. Hơn nữa, upstream điều chỉnh cả LR và trọng số o2m/o2o theo tổng số epoch: run 12ep **không tương đương checkpoint epoch 12 của run 24ep**.

Bài học đúng: **short-run ranking chưa dự báo đáng tin endpoint dài hơn**. Muốn kết luận dynamics phải so đường cong cùng seed/init/horizon, gồm LR, head weights và optimizer steps. C1 còn chỉ đổi regression floor ở stride16/32; stride8 vẫn là 0,01 như C0.

**5. Chạy diagnostics nào trước, không train thêm?**

Theo thứ tự, với **tám checkpoint**, giữ đúng official GT/ignore và toàn bộ ảnh kể cả ảnh không có prediction:

1. **Provenance và parity.** Lấy `protocol.json`, actual `args.yaml`, logs, checkpoint hashes; đọc đúng `c11_pipeline.py`. Hook branch trước fusion, xác nhận raw o2o/o2m. Tái lập cả hai cột với sai số AP≤10⁻⁴; audit conf, image/class caps, NMS threshold, timeout và số GT. Giải quyết chênh 12.003/12.037 GT của replay cũ.

2. **Raw pools và duplicate decomposition.** Decode cả hai branch trước `postprocess`; lưu anchor/class IDs. Chấm o2o không NMS, **cùng pool o2o+NMS**, o2m không NMS và o2m+NMS. Đo distinct-GT recall@0,50/0,75, duplicates cùng GT, background FP, wrong-class FP, cutoff/cap losses theo size/class/crowding. Không gọi pool đã top-1500 là toàn bộ raw pool.

3. **Score-swap hai chiều.** Giữ boxes/class/anchor pool của S; thay scores từ S_R và S_G tại cùng anchor/class, rồi làm chiều ngược lại. Giữ preprocessing/caps cố định. Tách learned score-swap khỏi GT oracle; gate +1 pp phải có paired scene-bootstrap CI. Không dùng nearest-box rematching tùy ý.

4. **Gradient replay không `optimizer.step()`.** Trên cùng checkpoint, minibatch và RNG state, chạy BCE/R/G/VFL hiện tại/VFL sửa đúng. Đo parameter norms theo backbone, o2m, o2o cls/box/angle; trước/sau unscale, accumulation và clipping. Kiểm trực tiếp o2o→backbone bằng zero; so global versus per-head clipping. Log overflow/skip khi có thể. **Checkpoint cuối không phục dựng được lịch sử clipping 24 epoch** nếu lịch sử đó chưa được lưu.

5. **Đọc `o2o_diag.jsonl` đúng nghĩa.** Nó chứa positive count, quality mass và norm logit gradient đã chia denominator; **không chứa parameter norm, duplicates, clip coefficient hoặc skipped steps**. Phân tầng thêm near-GT/far-background và size trong replay; không coi mean norm theo batch là norm gradient epoch.

6. **Geometry audit.** Trên cặp prediction–GT thật, so m24/m128/m256: similarity, gradient, assignment/target changes; kiểm aspect ratio lớn và hộp lệch nhau. Phân rã lỗi tâm, cạnh, góc và localization-versus-ranking theo size. Nếu còn epoch checkpoints trên runtime/Drive thì đọc chúng; runner hiện chỉ sao lưu `last.pt`.

**6. Quyết định nghiên cứu: giữ scale-adaptive support; kiểm cơ chế trước khi ghép module.**

Chuỗi bằng chứng hiện có không ủng hộ một câu chuyện duy nhất:

- **S0:** oracle/gradient probes mở giả thuyết; evaluator parity từng lỗi.
- **S1:** asymmetric `erf_obs` có sai optimum; o2o+NMS chỉ đóng khoảng 4,23% gap. “Chỉ duplicates/calibration” đã không đủ giải thích S1.
- **R1:** H2 có tín hiệu tốt; chưa phải H2Q và còn init/quadrature confounds.
- **R1-Replay:** không đạt gate cho exact-IoU target hoặc ownership rematching trên pool đã xét; teacher tiny gần hòa. Không có cơ sở hồi sinh blanket KD.
- **Stage-2:** blanket R thất bại ở primary endpoint; G mở lại câu hỏi optimizer balance; H2Q đáng giữ; S chưa có contribution xác nhận.

**Hướng mạnh nhất [giả thuyết]: scale-adaptive support geometry kết hợp supervision giữ được exclusivity, với optimizer coupling được kiểm soát.** Giá trị khoa học phải nằm ở một failure mechanism dự báo được và phép can thiệp loại được giải thích cạnh tranh.

Cách chọn can thiệp:

- Nếu global clipping giải thích thay đổi backbone/o2m: thử **per-head clipping** trước, có control đơn giản giảm cls gain/G.
- Nếu duplicates gần GT tăng rõ: thử **stratified negatives**, giữ áp lực suppression quanh GT và chỉ giảm far-background theo quy tắc khóa trước.
- Nếu cả hai chưa có bằng chứng: H2Q+G chỉ là **thí nghiệm control**, chưa phải phương pháp mới. Không ghép G+clipping+stratification cùng lúc.

“H2Q worked consistently at 12ep và 24ep” cần sửa thành: **họ H2 có tín hiệu cùng chiều ở hai pilot khác nhau**. R1 H2−C0: +0,728516 pp AP, +1,272666 pp AP_vt; Stage-2 H2Q−C0: +0,407713 và +1,271857 pp. AP_vt lặp lại đáng chú ý, nhưng khác seed, precision và init protocol; chưa phải replication sạch.

**Đã đủ TGRS chưa? Chưa. Có bắt buộc P2 để đủ không? Không.** [TGRS](https://www.grss-ieee.org/publications/transactions-on-geoscience-remote-sensing/) yêu cầu methodological advancement và bằng chứng thực nghiệm đầy đủ; [CVPR guidelines](https://cvpr.thecvf.com/Conferences/2026/ReviewerGuidelines) không coi SOTA hoặc số dataset là điều kiện đủ.

P2/stride4 chỉ nên mở khi diagnostics chỉ ra representation/resolution còn là bottleneck. Nó thay compute, candidate density và optimization, nên cần factorial baseline/method × P3/P2. **Multi-dataset validation có giá trị kiểm generality; P2 không tự tạo novelty.** Dataset thứ hai phải kiểm provenance độc lập; AI-TOD-v2/R không phải hai nguồn độc lập.

Hai câu reviewer sẽ hỏi vẫn chưa trả lời được: **“What is new here?” và “Where is the ablation?”** Cần đọc method+ablation của các prior gần như YOLOv10, VFL/GFL, NWD-RKA/DCFL và geometry losses; lượt này chưa xác lập novelty bằng full-method comparison.

AI slop cần tránh: gọi bandwidth heuristic là định luật cảm biến; gọi giảm negatives là giải quyết ownership; gọi clipping là “gradient conflict resolution”; đổi primary endpoint sang nms để tuyên bố gate thắng; dùng P2 cộng hai loss rồi đặt tên “unified framework”.

**7. CU: dừng batch hiện tại, giữ ngân sách cho phép thử có sức phân biệt.**

Pilot mất **30.697,4 giây = 8,527 giờ**, không phải 5,5–6 giờ. Với giả định cũ **3,25 CU/giờ**, chi phí khoảng **27,71 CU/seed**, hai seed còn lại **55,43 CU**. Đây là ngoại suy; cần lấy burn rate thật từ Colab.

Với khoảng **170 CU còn lại**, đề xuất các **trần chi**, không phải cam kết đủ mọi run:

| Giai đoạn | Trần CU | Điều kiện mở |
|---|---:|---|
| Zero-train diagnostics, numerical preflight | 4 | Làm trước |
| Pilot cơ chế đã chọn, tối đa 8 run | 28 | Parity/numerics đạt |
| Xác nhận trên seeds 29/43 | 40 | Pilot đạt gate mới khóa trước |
| Validation ngoài dataset hiện tại | 60 | Gain và cơ chế tái lập; dữ liệu sẵn sàng |
| Dự phòng, seed xác nhận bổ sung | 38 | Giữ chưa tiêu |
| **Tổng** | **170** | |

Pilot cơ chế nên bắt đầu bằng factorial **C0/H2Q × original/D**, trong đó D là **một** can thiệp được diagnostics chọn. Confirmation giữ C0, C1, H2Q và các control cần thiết; seed17 vẫn phải ghi là exploratory/selection seed.

Giữ yêu cầu hữu ích: AP/AP_vt vượt cả baseline theo margin khóa trước, mỗi seed dương, paired scene-CI dương, AP75 không giảm quá mức cho phép. **Không hạ ngưỡng vì H2Q hiện chỉ đạt +0,4077 pp.**

Tôi khuyến nghị dừng lịch chạy nguyên batch 29/43; **chưa thao tác dừng GPU**. Đã kiểm nguồn, số học và các lập luận bằng phản ví dụ CPU; chưa xác nhận cơ chế nhân quả, runtime evaluator trên Drive hoặc band venue. Bước tiếp là diagnostics và sửa tính hợp lệ của controls, trước mọi training mới.

Đã kiểm · Chưa kiểm · Bước tiếp