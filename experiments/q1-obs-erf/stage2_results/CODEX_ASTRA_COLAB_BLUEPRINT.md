Chốt thiết kế: **chạy diagnostic trước; Stage-3 chỉ được mở khi diagnostic hợp lệ và chọn được đúng một can thiệp.** Không chạy tiếp nguyên batch Stage-2 trên seeds 29/43.

Có hai yêu cầu cần sửa cách diễn đạt để tránh lặp lại lỗi audit:

- “Zero-bug” phải được chuyển thành **các kiểm tra bắt buộc, dừng khi sai, và checkpoint có thể kiểm chứng**. Chưa chạy checkpoint thật thì không thể chứng nhận notebook không lỗi.
- **15–20 phút là mục tiêu, không phải thời gian đã được chứng minh.** Tổng `eval_seconds` của tám arm đã là **1.440,2 giây**, chưa gồm gradient replay, score-swap và bootstrap. Có thể giảm bằng dùng chung raw forward/cache, nhưng không được giảm âm thầm số ảnh hoặc pool để đạt thời gian.

Tôi đã đọc năm file yêu cầu, các dependency liên quan, source Ultralytics `v8.4.174` và implementation VFL gốc; chạy thêm các phép thử CPU. Phiên này chỉ có quyền đọc nên chưa tạo file hoặc push.

**Các phát hiện mới ảnh hưởng trực tiếp đến thiết kế**

| Kiểm tra CPU | Kết quả |
|---|---|
| Self-test Stage-2 hiện tại | PASS, nhưng không bao phủ các phản ví dụ sau |
| H2Q: GT/pred `64×128`, lệch tâm `0,5 px`, góc `0,2 rad` | `m24–m128` similarity ≈ `5,96e-8`: đạt ở ca này |
| H2Q: GT `2×64`, pred `4×128`, lệch tâm `0,5 px`, cùng góc | `m24–m512` ≈ `0,004206`; `m48–m512` ≈ `0,001558`: không đạt |
| S: GT/pred `64×128`, lệch tâm `0,5 px`, góc `0,2 rad` | `m24–m256` similarity ≈ `0,001233`; gradient góc lệch ≈ `0,09732` |
| VFL đúng, 20 tổ hợp logit/target | Sai số gradient so với đạo hàm giải tích tối đa `1,11e-16` |

Vì vậy, **H2Q chưa có bảo đảm quadrature trên toàn miền `2×2 … 128×128`**. Chỉ nâng hằng số `m=24` thành `32` hoặc `48` không giải quyết được vấn đề.

Trong [raw replay hiện tại](/C:/Users/Asus/Downloads/New%20folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/round1_raw_replay.py:242), còn ba lỗi phải tránh tái sử dụng:

- Pool bị `topk_raw=1500`, mất full class scores và anchor IDs.
- Một số mẫu số GT chỉ tăng khi ảnh có prediction; ảnh có GT nhưng prediction rỗng bị bỏ.
- Hàm bootstrap không được gọi; nhánh fallback chỉ trả một dòng ghi chú.

---

**Với Phần A, khóa hợp đồng thực thi như sau.**

### 1. Đường dẫn, notebook và xử lý lỗi

Các đường dẫn giữ đúng convention hiện có:

```text
Git checkout:
  /content/nckh_gh
  branch: exp/q1-obs-erf

Runtime dependencies:
  /content/stage_repo/scripts/c11/
  /content/stage_repo/scripts/c11x/

Dataset:
  /content/aitodr/yolo_woX/aitodr.yaml
  /content/aitodr/yolo_woX/images/train/
  /content/aitodr/yolo_woX/images/val/
  /content/aitodr/labels_dota_val/

Saved Stage-2:
  /content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_stage2_l4/
    STAGE2_L4_SUMMARY_s17.json
    {ARM}_s17_ep24/
      last.pt
      completion.json
      protocol.json
      results.csv
      o2o_diag.jsonl
      eval_val_e2e.json
      eval_val_nms.json

New local diagnostic:
  /content/q1_stage2_s17_diag/

New Drive diagnostic:
  /content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_stage2_s17_diag/
    STAGE2_S17_DIAG.json
    manifest.json
    status.json
    arms/
    caches/
```

`ARM` chính xác:

```python
ARMS = ("C0", "C1", "H2Q", "S", "C1_R", "S_R", "S_V", "S_G")
```

**Checkpoint trên Drive nằm trực tiếp ở `{tag}/last.pt`.** Đường `{tag}/train/weights/last.pt` chỉ dùng trong runtime train trước khi runner flatten kết quả.

Notebook mới gồm sáu cell:

1. Cấu hình, deadline, `AUTO_DISCONNECT_WHEN_DONE = True`; kiểm CUDA và mount Drive.
2. Checkout commit đã khóa trên `exp/q1-obs-erf`; cài dependencies.
3. Setup dữ liệu, kiểm manifests/imports/checkpoints.
4. Preflight CUDA và benchmark nhỏ.
5. Chạy diagnostic; lưu kết quả từng arm/module.
6. Đọc lại output từ Drive, in verdict; disconnect trong `finally`.

Không dùng chuỗi `!python` như notebook cũ. Dùng:

```python
subprocess.run(command_as_list, check=True)
```

Clone/pull phải kiểm return code, remote URL, branch và commit SHA. Nếu checkout đã tồn tại, chỉ cập nhật bằng fast-forward; không chạy `rm -rf` hoặc reset checkout một cách mặc định.

**`setup_q1s1.py` phải được sửa cùng đợt triển khai.** Hiện file này chưa nhận CLI và còn bắt buộc copy hai checkpoint C11 cũ không cần cho diagnostic. Hợp đồng mới đề xuất:

```text
setup_q1s1.py --mode {s1,s17-diag,stage3}
```

Giữ `s1` tương thích cũ; hai mode mới bỏ bước staging `c11_A2_s4/s5`. Giữ converter và split hiện hành: `version="oc"`, `exclude_xview=True`, `val_frac=0.10`, `seed=0`.

Các flag mới trong blueprint là **đặc tả cần triển khai**, chưa phải flag đã tồn tại.

| Failure mode | Guard bắt buộc |
|---|---|
| Thiếu `c11_pipeline.py` | Kiểm source tại `Drive/.../scripts/c11/`, copy sang staging, kiểm `module.__file__` đúng staging; thiếu thì dừng trước GPU workload |
| Staging dùng code cũ | So hash source/destination; không chỉ kiểm “thư mục đã tồn tại” như setup hiện tại |
| Import nhầm module | Worker process mới; insert đúng `scripts/c11`, `scripts/c11x`; kiểm đường dẫn của từng module |
| Sai Ultralytics | `assert ultralytics.__version__ == "8.4.174"` và kiểm signature các method được override |
| Dependencies trôi | Giữ `shapely==2.2.0`; khóa chính xác SciPy/PyYAML/NumPy/Pandas trong lockfile sau clean-environment test; notebook so `importlib.metadata.version()` với lockfile |
| SciPy/PyYAML chưa có version lịch sử | Ghi `historical_version_unknown`; không bịa version Stage-2. Setup hiện tại chỉ pin Ultralytics/Shapely |
| Không có CUDA hoặc GPU khác | `assert torch.cuda.is_available()`; ghi GPU/VRAM/driver. Budget L4 không được áp nguyên cho A100/T4 |
| Extraction dở nhưng có `.flag` | Marker chỉ hợp lệ khi archive hash, danh sách file, số ảnh/nhãn và manifest đều khớp |
| Setup đụng test labels | Chỉ extract thành viên archive thuộc trainval; không gọi loader/evaluator với test |
| Split thay đổi | So stem manifest/hash; kiểm train/val disjoint và parent-scene overlap |
| Thiếu `results.csv`/`o2o_diag.jsonl` | Ghi rõ thiếu provenance; tiếp tục phần đọc được nhưng `decision.status="BLOCKED"` |
| Checkpoint hỏng | Hash, CPU load, finite tensors, `nc=8`, OBB26, đủ cả hai branch |
| OOM vì `max_det=12000` | Tách batch forward khỏi postprocess; xử lý từng ảnh; NMS theo block; không giảm detection cap âm thầm |
| NMS timeout bỏ ảnh cuối batch | Bắt warning/time-limit; assert đủ toàn bộ stems, kể cả ảnh có output rỗng |
| S_V chậm/hang | Worker subprocess có heartbeat theo ảnh/phase, timeout theo deadline; terminate process khi treo, lưu `TIMEOUT`, không ghi PASS |
| Drive quota/disconnect | Copy file tạm, kiểm hash đọc lại, publish manifest cuối; retry có giới hạn, không bắt đầu arm kế tiếp nếu sync thất bại |
| Notebook báo hoàn tất dù worker lỗi | `rc==0`, schema hợp lệ, toàn bộ module đủ, readback Drive đạt mới ghi `complete=true` |

Không thể khóa trung thực version SciPy/PyYAML của run lịch sử từ các file hiện có. Việc chọn version triển khai mới phải được ghi là **environment mới đã kiểm**, không phải environment Stage-2 đã khôi phục chính xác.

### 2. M1 — Provenance, branch và GT ledger

Nguồn chính là `summary["runs"][f"{arm}_s17_ep24"]`, không phải key `"arms"` của replay Round-1.

Mỗi arm phải đối chiếu:

- `protocol.json`, `completion.json`, checkpoint SHA, lịch sử epoch trong CSV.
- Epoch IDs liên tục, số dòng diagnostics, loss/time hữu hạn.
- `o2o_diag.jsonl`: positive count, quality mass, logit-gradient summaries; không diễn giải chúng thành parameter-gradient norms.
- Code manifest của `c11_pipeline`, evaluator, bootstrap, data converter, assigner và package versions.
- Checkpoint là live model hay EMA; checkpoint cuối có thể đã strip optimizer.

**Xác minh branch phải bằng runtime.**

Upstream [Detect/OBB26](https://github.com/ultralytics/ultralytics/blob/v8.4.174/ultralytics/nn/modules/head.py) và [BasePredictor](https://github.com/ultralytics/ultralytics/blob/v8.4.174/ultralytics/engine/predictor.py) cho thấy `nms=False` chọn o2o; nhưng phải kiểm chính `c11_pipeline.py` trên Drive:

1. Hook `OBB26.forward`, ghi `end2end`, trạng thái các subhead và output shape.
2. Spy `_inference()` để xác định raw dictionary nào được decode.
3. So tensor decoded được chọn với raw o2o/o2m tương ứng.
4. Đọc lại `cp.EVAL` và toàn bộ predictor args đã resolve.

**Chỉ thấy cả hai subhead chạy không chứng minh branch nào được dùng.** Không tái sử dụng một model đã fuse để chuyển qua branch còn lại: fusion có thể xóa branch.

Parity yêu cầu cho **cả hai cột, cả tám arm**:

```text
abs(replayed_metric - recorded_metric) <= 1e-4
metrics = AP, AP50, AP75, AP_vt, AP_t, AP_s, AP_m
```

Đơn vị ở đây là AP `[0,1]`, không phải pp. Thiếu metric hoặc thiếu recorded value là lỗi, không thay bằng zero.

GT reconciliation phải tạo bảng theo stem:

```text
raw_annotations
unknown_class
invalid_geometry
ignored_annotations
excluded_source_annotations
official_evaluable_gt
training_filtered_lt2px
```

Đếm GT độc lập trước khi đọc predictions. Giữ toàn bộ ảnh trong manifest.

**Chênh 12.003/12.037 hiện chưa được giải thích.** Phải xuất danh sách instance tạo ra chênh lệch 34 và kiểm identity:

```text
sum(per_image_official_gt) == evaluator_reported_gt
```

Không hard-code 12.003 chỉ vì header notebook ghi vậy.

### 3. M2 — Gradient replay không cập nhật weights

Chạy hai loại probe, lưu tách biệt:

- **Native replay:** `C0`, `H2Q`, `S`, `S_R`, `S_G`, `S_V_old`, `S_V_fixed`.
- **Matched replay:** trên cùng weights/inputs/targets, chỉ đổi BCE/R/G/VFL-old/VFL-true.

`S_V_fixed` dùng chính checkpoint `S_V`; đây là counterfactual loss, không phải checkpoint đã train bằng VFL đúng.

Quy trình bắt buộc:

1. Minibatch thật, `batch=16`, order/RNG khóa; train và val riêng.
2. Head ở training mode để thực sự có `x.detach()`. BN buffers được snapshot/restore; thêm probe BN-frozen để kiểm tính ổn định.
3. Khôi phục state, buffers, RNG trước mỗi condition; `zero_grad(set_to_none=True)`.
4. Giữ chính xác normalization, loss gains và hệ số o2m/o2o của criterion.
5. `autocast`, `GradScaler.scale(loss.sum()).backward()`, rồi unscale **một lần tại optimizer boundary**.
6. Không gọi `optimizer.step()` hoặc `scaler.step()`. Gắn guard khiến hai lời gọi này phát sinh exception.
7. Hash model/buffers trước và sau khi restore phải giống nhau.

Đặc biệt, `batch=16` không đồng nghĩa effective batch bằng 16. Phải đọc `nbs`/accumulation thực tế; probe cả một microbatch và accumulation window hoàn chỉnh. Ghi rõ head schedule; checkpoint cuối không tái tạo được lịch sử gradient ở các epoch trước.

Parameter groups phải disjoint và phủ hết trainable parameters:

```text
backbone
neck
o2m: cv2 + cv3 + cv4
o2o_cls: one2one_cv3
o2o_box: one2one_cv2
o2o_angle: one2one_cv4
```

Không bỏ neck khỏi `g_total`.

Mỗi record xuất:

```text
norm_scaled_*
norm_unscaled_backbone
norm_unscaled_neck
norm_unscaled_o2m
norm_unscaled_o2o_cls/box/angle
norm_unscaled_o2o
norm_unscaled_total
clip_coef_theoretical
clip_coef_actual
amp_scale
nonfinite_grad_count
would_skip_step
accumulation_steps
o2m_gain / o2o_gain
```

Công thức kiểm coupling `[derived]`:

\[
c=\min\left(1,\frac{10}{\sqrt{\|g_{\rm shared}\|^2+\|g_{\rm o2o}\|^2}}\right),
\qquad
g_{\rm shared}^{\rm clipped}=c\,g_{\rm shared}.
\]

`shared = backbone + neck + o2m`. Đo thêm hệ số thực tế của PyTorch, vốn có epsilon trong implementation.

Kiểm detach:

```text
o2o-only backward:
  norm(o2o) > 0
  every backbone/neck/o2m grad is None or identically zero
```

Không chấp nhận PASS từ backward rỗng.

**Giới hạn suy luận:** công thức này không nói clipping đã gây AP khác nhau trong 24 epoch. Phản ví dụ: tổng norm dưới 10 thì coupling qua clipping bằng zero. M2 chỉ xác định checkpoint hiện tại có nhạy với cơ chế này hay không.

### 4. M3 — Hai raw branches, bốn điều kiện, toàn bộ tám arm

Dùng model **chưa fuse**, không dùng output đã qua `postprocess()` làm raw pool.

Ở `800×800`, nếu strides đúng `[8,16,32]`, số anchors phải là:

```text
100*100 + 50*50 + 25*25 = 13,125
```

Assert từ feature shapes thực tế, không dựa riêng vào con số này.

Lưu trước mọi argmax/top-k:

```text
stem, preprocessing_hash
anchor_id, level, iy, ix, stride, anchor_xy
boxes_xywhr[A,5]
scores[A,8]
```

Pool gốc là universe `anchor × class`. Cả bốn điều kiện dùng cùng chính sách class expansion đã khóa:

| Điều kiện | Geometry/scores | Suppression |
|---|---|---|
| `o2o_raw` | o2o | Không |
| `o2o_nms` | Chính pool o2o | NMS |
| `o2m_raw` | o2m | Không |
| `o2m_nms` | Chính pool o2m | NMS |

Tách rõ hai tầng:

- `official_parity`: tái lập nguyên preprocessing, class selection, caps và NMS lịch sử.
- `controlled_raw`: cùng luật class expansion/cutoff giữa các branch để cô lập can thiệp.

`AP_official` vẫn có cap của evaluator. “Uncapped” dùng cho **pool/recall/counts trước cap**, không biến official AP thành metric khác.

Đếm tại `conf >= 0.001/0.05/0.25`, báo cả số anchors và số anchor-class entries. Ghi mọi cap, số bị loại và mất recall do cap. Không reuse `topk_raw=1500`.

**NMS:** lấy threshold/semantics từ evaluator đã kiểm. Upstream hiện dùng `TorchNMS.fast_nms` với `batch_probiou`, không phải mặc nhiên polygon greedy NMS. Phiên bản tiết kiệm RAM phải tính theo block và chứng minh output tương đương; không đổi thuật toán rồi gọi là tối ưu tốc độ.

**FP decomposition**, sau khi áp đúng ignore semantics của evaluator:

- TP: matching hợp lệ theo score/class/IoU.
- Duplicate FP: cùng class, `IoU>=0.5` với GT đã có đại diện.
- Wrong-class FP: không đủ same-class match nhưng overlap `>=0.5` với GT lớp khác.
- Localization/near miss: overlap dương nhưng không đủ điều kiện trên.
- Far-background FP: không overlap GT hợp lệ; ảnh hưởng vùng ignore xử lý theo evaluator.

Báo `duplicates_per_gt` với ownership/tie-break cố định, tránh một prediction bị đếm cho nhiều GT.

Xuất hai recall khác nhau:

- `covered_gt_recall`: mỗi GT có ít nhất một prediction đạt threshold.
- `one_to_one_recall`: cardinality matching, prediction chỉ dùng một lần.

Không dùng reward cố định `10+IoU` của replay cũ để khẳng định maximum cardinality. Phản ví dụ CPU với 30 GT cho 29 match dù tồn tại 30. Dùng maximum bipartite matching thật.

Timing phải có:

```text
load_weights_sec
image_io_sec
preprocess_sec
forward_cuda_sec
decode_sec
device_to_host_sec
nms_sec
polygon_iou_sec
official_eval_sec
cache_write_sec
drive_sync_sec
```

Đồng bộ CUDA tại ranh giới đo. Lưu prediction count và p50/p95/max thời gian mỗi ảnh.

**783,4 giây của S_V là tổng hai lượt predict+eval.** M3 có thể xác định phase gây chậm trong replay mới; không thể tái dựng chắc chắn breakdown lịch sử nếu log cũ không lưu.

### 5. M4 — Score swap đúng anchor/class và CI

Ba cặp, mỗi cặp hai chiều:

```text
S <-> S_R
S <-> S_G
C0 <-> H2Q
```

Counterfactual `[design]`:

\[
P_{A\leftarrow B}(a,c)=
\bigl(\mathrm{box}_A(a),\,c,\,\mathrm{score}_B(a,c)\bigr).
\]

Trước swap phải assert:

```text
same image/preprocessing/feature shapes/class order
equal anchor IDs, coordinates, strides and level ordering
```

Sau swap mới áp threshold, top-k/caps và NMS đã khóa. So với `A <- A` trên cùng universe. Không lọc theo donor hoặc receiver trước swap; không nearest-box matching.

Bootstrap:

- `B=2000`, seed riêng cố định trong protocol.
- Có parent-scene mapping đã kiểm; dùng `ad.scene_key` chỉ sau khi audit mapping.
- Resample cùng scene multiplicities cho cả hai condition; giữ mọi tile.
- Recompute pooled AP, không trung bình AP từng ảnh.
- Lưu point estimate, percentile 95% CI, số clusters và số replicate không xác định.
- Không fallback im lặng thành image bootstrap.

Các API hiện có đáng kiểm là `evaluate_with_cache` và `multi_pair_bootstrap`; không giả định tồn tại `paired_bootstrap`.

Scene CI chỉ đo bất định theo scene **có điều kiện trên weights s17**. Nó không thay thế seed replication và không biến lựa chọn trên validation thành xác nhận độc lập.

### 6. M5 — Geometry và quadrature

Lấy pred–GT pairs thật từ H2Q/S, phân tầng theo bins của official evaluator, class, aspect ratio và crowding. Lưu thêm unmatched GT; không chỉ phân tích TP rồi bỏ những vật khó.

Đo:

- Center error bằng pixel và chuẩn hóa theo cạnh GT.
- Width/height log-ratio.
- Angle error với periodicity `π`, xét equivalence khi swap `w/h`.
- Near-square ambiguity; không diễn giải góc hộp vuông như semantic heading.
- Geometry oracle thay riêng center, `wh`, angle, rồi tất cả; ghi rõ là oracle.

Tính trên cùng pair:

```text
m = 24, 32, 48, 128
reference = converged higher-precision integration
```

`m=128` chỉ là comparator, **không tự là ground truth**. Nếu `128→256` chưa hội tụ, tiếp tục `512` hoặc adaptive reference.

Kiểm similarity, gradients theo năm tọa độ, TAL assignment flip, quality mass và loss. Numerical repair chưa chứng minh S hữu ích; mặc định vẫn bỏ S khỏi Stage-3.

### 7. Schema output và deadline

`STAGE2_S17_DIAG.json` cần versioned schema, không chỉ một dict tùy ý:

```json
{
  "schema_version": "stage2-s17-diag/v1",
  "status": "INCOMPLETE",
  "complete": false,
  "provenance": {
    "git_commit": null,
    "code_sha256": null,
    "environment_sha256": null,
    "dataset_manifest_sha256": null,
    "scene_manifest_sha256": null,
    "summary_sha256": null
  },
  "budget": {
    "cu_per_hour": null,
    "cu_rate_source": null,
    "wall_limit_sec": 1200,
    "elapsed_sec": null,
    "estimated_cu": null
  },
  "M1": {
    "status": "PENDING",
    "gt_reconciliation": null,
    "arms": {}
  },
  "M2": {
    "status": "PENDING",
    "records": [],
    "detach_checks": [],
    "clipping_sensitivity": null
  },
  "M3": {
    "status": "PENDING",
    "arms": {}
  },
  "M4": {
    "status": "PENDING",
    "swaps": [],
    "bootstrap": null
  },
  "M5": {
    "status": "PENDING",
    "geometry": [],
    "quadrature": []
  },
  "decision": {
    "status": "BLOCKED",
    "intervention": "none",
    "gate_version": "stage3-routing/v1",
    "gate_values": {},
    "reason_codes": []
  },
  "errors": [],
  "artifacts": []
}
```

Hợp đồng record bắt buộc:

| Record | Trường chính |
|---|---|
| `M1.arms[arm]` | checkpoint/hash/log completeness, branch evidence, recorded/replayed metrics, metric deltas, parity pass |
| `M2.records[]` | source checkpoint, loss mode, target policy, split/batch IDs, accumulation/schedule/scaler, mọi norms và clipping/overflow fields |
| `M3.arms[arm].conditions[mode]` | pool policy, caps, metrics, counts theo confidence, recalls, FP strata, timing |
| `M4.swaps[]` | receiver/donor/branch, alignment hash, own/swapped metrics, paired delta/CI |
| `M5.quadrature[]` | pair/stratum, bandwidth, tested resolutions, reference convergence, similarity/gradient errors |
| `artifacts[]` | relative path, size, SHA256 |

Quy ước: AP/recall ở `[0,1]`; hậu tố `_pp` mới nhân 100. Không có NaN/Infinity; giá trị chưa đo là `null`, kèm status/reason. JSON ghi với `allow_nan=False`.

Watchdog đếm cả setup, compute và sync. Chừa thời gian sync trước deadline. Hết thời gian → lưu `INCOMPLETE`, `decision=BLOCKED`, disconnect; **không chọn D từ output thiếu**.

CLI dự kiến:

```bash
python /content/stage2_s17_diag.py \
  --repo /content/stage_repo \
  --data /content/aitodr/yolo_woX/aitodr.yaml \
  --val-images /content/aitodr/yolo_woX/images/val \
  --val-labels /content/aitodr/labels_dota_val \
  --stage2-dir /content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_stage2_l4 \
  --out /content/q1_stage2_s17_diag \
  --drive-out /content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_stage2_s17_diag \
  --batch 16 --bootstrap 2000 --wall-seconds 1200
```

### 8. Decision tree chọn D

**Mọi threshold dưới đây là `[design]`, phải commit trước khi đọc diagnostic.** Chúng là quy tắc chọn thí nghiệm, không phải định luật xác định nguyên nhân.

Gate chung: tám arm đủ provenance/parity, GT reconciled, raw accounting đầy đủ, detach đúng, bootstrap hợp lệ. Nonfinite gradients hoặc bất kỳ required module chưa xong → `BLOCKED`.

**Case 1 → `intervention=head_clip`**

Trên matched replay, giữ nguyên shared gradient, chỉ đổi o2o loss:

- Fraction optimizer-boundary probes bị global clipping `>=50%`.
- Median thay đổi shared gradient norm sau clipping `>=20%` giữa BCE và R/G.
- Hiệu ứng cùng chiều ở train và val, xuất hiện trong `>=75%` paired windows.
- Không bị giải thích bởi overflow/skipped-step.

Kết luận được phép: **“clipping-sensitive; ưu tiên kiểm can thiệp clipping.”**

Không được ghi “đã chứng minh clipping chi phối Stage-2”.

**Case 2 → `intervention=stratified_neg`**

Chỉ xét khi Case 1 không đạt:

- `S_R−S` giảm AP ít nhất `0,50 pp` trên cùng controlled o2o pool.
- Duplicate FP/GT tăng ít nhất `25%` và tăng tuyệt đối ít nhất `0,10`, tại cả confidence `0,05` và `0,25`.
- GT-oracle removal chỉ loại duplicates đóng `>=50%` AP deficit; paired CI của rescue dương.
- Far-background removal oracle tăng `AP_vt >=0,50 pp`, CI dương.
- M2 cho thấy far-background chiếm `>=50%` squared classification-gradient norm của các negative entries trên train probes.

Oracle chỉ hỗ trợ chọn giả thuyết cần train; không chứng minh giảm background loss sẽ cải thiện detector.

Nếu cả hai case đạt, ưu tiên `head_clip` để kiểm coupling trước; chưa ghép hai can thiệp.

**Case 3 → `intervention=none`, không mở factorial D**

Nếu hai cơ chế không rõ hoặc evidence mâu thuẫn:

- Chỉ giữ kiểm soát `C0` và H2Q với quadrature đã sửa.
- Điều tra trade-off AP75/AP_m bằng M5.
- P2 chỉ được mở thành protocol riêng nếu raw recall thấp còn tồn tại sau kiểm assignment/geometry/ranking. Không suy “recall thấp ⇒ representation bottleneck”.
- Không tạo các arm `_D` trùng baseline khi `D=none`.

---

**Với Phần B, implementation nên khóa như sau.**

### 9. VFL đúng và numerical tests

Theo [implementation VarifocalNet gốc](https://github.com/hyz-xmaster/VarifocalNet/blob/master/mmdet/models/losses/varifocal_loss.py), focal weight phải giữ gradient theo prediction.

```python
# Standard VFL kernel; quality targets remain stop-gradient.
def vfl_elementwise(logits, quality):
    z = logits.float()
    q = quality.detach().float()
    p = z.sigmoid()
    weight = torch.where(q > 0, q, 0.75 * p.square())
    return F.binary_cross_entropy_with_logits(
        z, q, reduction="none"
    ) * weight
```

Giữ denominator, loss gain, batch multiplier và E2E head schedule giống BCE control.

Ở đây quality vẫn là TAL target của detector. Đây là **standard VFL kernel với target của protocol hiện tại**, không phải tái lập toàn bộ VarifocalNet hoặc tự đổi target thành exact polygon IoU.

Đạo hàm `[derived]`, với negative và `softplus(z)=-log(1-p)`:

\[
\frac{\partial L}{\partial z}
=\alpha p^\gamma
\left[p+\gamma(1-p)\operatorname{softplus}(z)\right].
\]

Với positive: \(\partial L/\partial z=q(p-q)\), vì `q` detached.

Test bắt buộc:

```python
z = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
q = torch.zeros_like(z)
p = z.sigmoid()
loss = 0.75 * p.square() * F.binary_cross_entropy_with_logits(
    z, q, reduction="none"
)
grad, = torch.autograd.grad(loss.sum(), z)

expected = 0.75 * (0.5**3 + 2 * 0.5**2 * 0.5 * math.log(2))
assert abs(grad.item() - expected) < 1e-12
# expected = 0.22371509635498976
# Detached implementation gives 0.09375.
```

Thêm targets `0/0.1/0.7/1`, logits `-20/-3/0/2/20`, empty-positive batch và extreme logits. Công thức đạo hàm xác nhận kernel, không dự báo AP.

### 10. Quadrature: dùng resolution theo bandwidth

Khuyến nghị triển khai **composite Gauss–Legendre**, thay vì global `m` cố định.

Thiết kế `[design]`:

- Chia mỗi trục miền prediction thành đoạn dài tối đa `4σ`.
- Dùng 8-point Gauss–Legendre mỗi đoạn.
- Tính fine/coarse riêng theo bandwidth tương ứng.
- Bucket các pair theo số đoạn; chunk theo tổng node budget, không giữ `chunk=4096` bất kể resolution.
- Kiểm hội tụ bằng chia đôi đoạn: `4σ → 2σ → σ`.
- Geometry chạy FP32 ngoài autocast; reference CPU FP64.
- Resolution lựa chọn từ detached dimensions; vẫn giữ autograd qua tọa độ nodes và weights vật lý.

Prototype CPU vừa chạy trên năm ca khó cho chênh `4σ` so với `σ` tối đa khoảng `5,47e-9` ở similarity và `6,90e-9` ở gradient góc. **Đây là bằng chứng khả thi ban đầu, chưa phải full-suite certification.**

Release gate:

- Quét dimensions `2…128`, aspect ratios, containment, scale mismatch, translation, rotations, near-touching và identity.
- Thêm kích thước prediction ngoài khoảng GT vì model không bị giới hạn ở 128 px.
- So với reference đã hội tụ; similarity và gradient errors `<=1e-4` theo tọa độ/đơn vị đã khóa.
- Kiểm unclamped ratio để clamp `[0,1]` không che sai số.
- Kiểm TAL và regression dùng cùng kernel/precision.
- Runtime ghi resolution distribution; pair ngoài miền đã kiểm phải refine hoặc báo lỗi, không fallback âm thầm về m24.

Không tuyên bố finite test suite chứng minh sai số trên mọi hộp liên tục.

### 11. D phải là một thay đổi có thể nhận dạng

**`head_clip`**

Hai groups:

```text
A = backbone + neck + o2m
B = o2o
```

Budget cố định `[design]`:

\[
B_A=B_B=10/\sqrt{2},\qquad B_A^2+B_B^2=100.
\]

Clip độc lập mỗi group sau unscale, trước optimizer step. Không clip mỗi group ở 10, vì như vậy norm tổng có thể tới `14,142`. Không global-renormalize lần nữa vì sẽ đưa coupling trở lại.

Đây là bảo toàn **trần gradient norm**, không bảo đảm parameter-update norm giống nhau dưới momentum, weight decay và learning-rate groups.

`cls_gain=0.1` là **arm control riêng**, không ghép vào D.

**`stratified_neg`**

Dùng GT của **current training image** và detached current predictions. Không dùng validation/test GT hoặc labels cached từ diagnostic.

Định nghĩa `[design]`, cho anchor-class entry `(a,c)`:

- `P`: positive assignment; luôn được bảo vệ, kể cả assigned entry có quality bằng zero.
- `N_near`: negative, cùng class và exact polygon IoU với một GT `>=0.5`.
- `N_far`: negative, prediction không giao với bất kỳ GT/vùng ignore được bảo vệ.
- `N_other`: negative còn lại, gồm wrong-class overlap và localization near misses.

Loss weight:

```text
P, N_near, N_other -> 1.0
N_far             -> 0.1
```

Giữ targets, assignment và denominator nguyên trạng.

Hot path chỉ cần xác định `N_far`; với OBB có thể dùng separating-axis test theo block, bảo vệ cả trường hợp chạm biên/không chắc do số học. Không cần tính exact IoU cho mọi anchor chỉ để biết weight. `N_near` dùng exact IoU khi kiểm decomposition.

Phải bảo vệ GT nhỏ bị loss upstream lọc `<2 px` và vùng ignore khỏi việc bị gọi nhầm là far-background. Dataset adapter phải giữ metadata này sau transform.

`0.5` và `0.1` là operational choices được khóa; không gọi chúng “zero heuristic” hay kết quả suy ra tất yếu.

### 12. Trainer, provenance, resume và instrumentation

`stage3_train.py` nên dùng trainer/criterion subclass, hạn chế monkey-patch global. Phần mới phải kiểm signature đối với `8.4.174`.

Tại `on_train_start`:

```text
assert nc == 8
assert actual_batch == 16
assert effective AMP enabled
assert dataset/split/recipe hashes match
hash actual trainer model state_dict
compare init hash against same-seed reference
```

Hash weights gồm tên, shape, dtype và bytes. Hash ở thời điểm này mới chứng nhận model dataset-matched; hash trước `model.train()` không đủ.

`code_sha256` phải bao phủ sorted manifest của:

```text
stage3_train.py
run_stage3_l4.py
shared loss/quadrature/eval helpers
c11x_assign.py
c11x_train.py
c11_pipeline.py
aitodr_data.py
aitodr_evalkit.py
c11_bootstrap.py
dependency lock
```

`protocol_sha256` bao phủ arm/intervention/seed, recipe đã resolve, head schedule, initialization file SHA, data/split/evaluation manifests, numerical policy và DIAG SHA. Không đưa timestamp hoặc output path vào scientific protocol hash.

**Phân biệt skip với resume:**

- Skip completed run: `complete is True`, code/protocol/environment hashes khớp, CSV đủ 24 epoch, checkpoint hash đúng, load/forward được, evaluation đủ.
- Resume interrupted run: `complete=False`; cần full training state, optimizer, scaler, scheduler, criterion updates, RNG, EMA và accumulation state tại checkpoint boundary.
- Final `last.pt` đã strip optimizer không được dùng như exact training resume.
- Nếu chưa kiểm được resume tương đương uninterrupted run, bản đầu chỉ hỗ trợ **skip arm đã hoàn tất**, restart arm dở vào attempt mới và ghi rõ.

Runner cũ không đủ các điều kiện này: [run_stage2_l4.py](/C:/Users/Asus/Downloads/New%20folder/nckh-group7-tiny-obb/scripts/q1_obs_erf/run_stage2_l4.py:45).

Instrumentation nằm ngay trong `optimizer_step`, **sau unscale và trước clip**, không ở callback batch-end khi gradient có thể đã bị xóa:

```text
clip_coef_mean/min
clip_coef_shared_mean/min
clip_coef_o2o_mean/min
frac_steps_clipped
attempted_steps / successful_steps
amp_skipped_steps
grad_backbone/neck/o2m/o2o mean/max
o2o_pos_count / o2o_qmass
actual_batch / accumulation
head weights / learning rates
```

Với VFL, không dùng `(p-q)*weight` làm toàn bộ gradient: biểu thức đó thiếu đạo hàm focal weight.

Đếm optimizer step thực sự được gọi để xác định AMP skip; không chỉ suy từ scaler giảm. Logging phải giữ nguyên hành vi optimizer/EMA của control, không lén sửa thêm EMA semantics.

Upstream có tự giảm batch sau OOM. Stage-3 phải phát hiện và dừng; không chấp nhận một arm tự chuyển từ 16 xuống 8. Đồng thời, `val=False` vẫn có thể chạy validation cuối trong upstream: log riêng, và không dùng nó thay official evaluation.

Evaluation cuối ghi:

```text
e2e_sec, nms_sec
n_preds_e2e, n_preds_nms
forward/postprocess/evaluator seconds
n_images_expected, n_images_completed
timeout/truncation flags
```

Save training checkpoint trước evaluation. Eval timeout → giữ `train_complete=true`, `eval_complete=false`; rerun evaluation, không train lại.

### 13. Ma trận arm và seed

Pilot dùng **seed 29**, sau khi D được chọn từ s17 và protocol đã commit.

Seed 29 giảm phụ thuộc vào realization đã dùng chọn hướng; nhưng sau khi dùng để chọn phương pháp, nó vẫn là **selection/pilot seed**, không phải confirmation.

| Arm | Mục đích |
|---|---|
| `C0` | Baseline cùng implementation/instrumentation mới |
| `H2Q` | Hiệu ứng geometry với quadrature đã sửa |
| `C0_D` | Hiệu ứng D không cần H2Q |
| `H2Q_D` | Tổ hợp và interaction geometry × D |
| `H2Q_VFL_true` | Competitor kernel chuẩn |
| `H2Q_cls_gain` | Chỉ khi D là clipping: control giảm toàn bộ o2o cls gain xuống 0.1 |

Bốn arm đầu là factorial cốt lõi. Không mặc định thêm `H2Q_G_param`; nó tăng chi phí backward và thêm cơ chế mới. Bỏ S khỏi batch này.

Interaction `[design]`:

\[
I=(AP_{H2Q_D}-AP_{H2Q})-(AP_{C0_D}-AP_{C0}).
\]

Interaction có ý nghĩa không tự xác nhận novelty hoặc historical mechanism.

Runner dự kiến:

```bash
python /content/run_stage3_l4.py \
  --intervention head_clip \
  --diag /content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_stage2_s17_diag/STAGE2_S17_DIAG.json \
  --seeds 29 --epochs 24
```

Đổi duy nhất `--intervention` sang `stratified_neg` khi DIAG chọn nhánh đó. Runner tự sinh matrix tương ứng và từ chối nếu flag khác `decision.intervention`.

### 14. CU và Go/Kill gates

Từ JSON Stage-2:

```text
Mean train = 3,652.675 s = 1.0146 h/arm
Mean eval  =   180.025 s
All-in     = 3,837.175 s = 1.06588 h/arm
```

`3650 s` không phải `1,05 h`; phần eval/setup mới đưa all-in lên khoảng `1,066 h`.

Ước lượng, chưa tính numerical overhead mới:

| Batch | Giờ | CU nếu 3,25 CU/h | Có dự phòng 15% |
|---|---:|---:|---:|
| Pilot 5 arms | 5,329 | 17,32 | 19,92 |
| Pilot 6 arms | 6,395 | 20,78 | 23,90 |
| Confirmation 5 arms × 2 seeds | 10,659 | 34,64 | 39,84 |
| Confirmation 4 arms × 3 seeds | 12,791 | 41,57 | 47,80 |

**3,25 CU/h chỉ là giả định.** Phải nhập burn rate thực trong Colab; ở 10 CU/h, pilot 6 arms đã khoảng 63,95 CU trước dự phòng. Runner không mở batch nếu projected cost vượt allocation.

Gate pilot `[design]`, primary endpoint vẫn là official **e2e**:

- `H2Q_D−C0`: `ΔAP>=0,50 pp`, `ΔAP_vt>=0,50 pp`.
- `H2Q_D−H2Q`: `ΔAP>=0,20 pp`, `ΔAP_vt>=0`.
- AP75 giảm không quá `0,20 pp`; AP_m giảm không quá `0,50 pp`.
- Paired scene CI của contrast chính dương.
- Instrumentation xác nhận can thiệp hoạt động đúng như dự đoán; không có batch drift, missing images hoặc invalid evaluation.
- Nếu simple gain/VFL control đạt tương đương hoặc hơn, không nâng D thành đóng góp riêng.
- Không đạt → dừng confirmation; không hạ margin hoặc chuyển primary sang nms.

Confirmation trong trần **40 CU ở rate 3,25**, dự kiến:

```text
seeds = 43, 61
arms  = C0, C1, H2Q, C0_D, H2Q_D
```

Đây là replication hai seed; không gọi là bằng chứng seed uncertainty mạnh. Không gộp seed 29 vào confirmatory estimate.

Giữ gate so với **cả C0 và C1**: mean gains AP/AP_vt đạt `0,50 pp`, mỗi seed dương, scene CI dương, AP75 guardrail đạt. C1 Stage-2 seed17 không thay thế C1 matched ở Stage-3.

Nếu muốn xác nhận thêm VFL/cls-gain superiority hoặc ba seeds, cần ngân sách bổ sung. Không thể nhét mọi control vào 40 CU mà vẫn giữ thời lượng quan sát được.

### 15. Checklist phải pass trước batch dài

**CPU/CI trước push**

- Parse/validate cả notebook và CLI; chạy `--help`, `--self-test`.
- Clean Linux environment cài được lockfile; version/API assertions đạt.
- VFL analytical gradients, finite differences và extreme logits đạt.
- Quadrature full-domain stress suite, reference convergence, symmetry đúng phạm vi, identity/stationarity và gradients đạt.
- Parameter groups disjoint/exhaustive; fixed clipping budgets đúng.
- o2o-only backward thật: o2o nonzero, backbone/neck zero.
- Baseline new criterion khớp upstream loss/grad khi mọi intervention tắt.
- All-negative/empty-GT/ignored-GT/tiny-filtered-GT batches không NaN.
- Raw decode giữ đủ anchors/classes; self-swap bằng identity.
- NMS block implementation khớp upstream trên ties, empty/dense pools và threshold boundaries.
- GT denominator giữ ảnh prediction rỗng; matching phản ví dụ 30×30 được sửa.
- Bootstrap toy scenes khớp explicit duplicated-dataset evaluation.
- Completion/protocol mismatch, corrupt checkpoint và failed sync đều không bị skip như completed.
- Interrupted resume chỉ được bật nếu test uninterrupted-versus-resumed đạt.
- `git diff --check`, kiểm tracked/ignored files, không có data/weights/secrets.

**Colab preflight mục tiêu hai phút, sau khi setup/data hoàn tất**

- Import toàn bộ C11 API; hash/provenance contract đạt.
- Load tám checkpoints CPU, một checkpoint CUDA; xác minh OBB26/branches.
- Real batch=16 qua forward/backward AMP với criterion mới; kiểm peak VRAM.
- Một batch đông GT và một batch ít/rỗng GT qua các loss modes.
- Hai optimizer boundaries trên model throwaway để kiểm instrumentation, clipping, AMP, save/load; không ghi vào scientific run.
- Một ảnh dense qua raw decode, NMS và official evaluator.
- Ghi/readback/hash một artifact trên Drive.
- Benchmark numerical kernel và dự báo toàn batch; quá memory/time budget thì dừng.

Preflight hai phút không bao gồm full numerical suite hoặc full-val parity; hai việc đó phải hoàn tất trước. Nếu preflight cần lâu hơn để kiểm đúng, không bỏ test chỉ để giữ nhãn “hai phút”.

**Đã kiểm:** source tại commit local `085848e`, API upstream cần dùng, số học thời gian/CU, VFL derivatives, các phản ví dụ quadrature và phản biện độc lập về thiết kế.

**Chưa kiểm:** `c11_pipeline.py` thực trên Drive, tám checkpoint/logs, GT discrepancy, CUDA/Colab, full bootstrap và numerical kernel mới trên toàn bộ miền. Vì vậy hiện là blueprint có kiểm chứng từng phần, chưa phải bản notebook được chứng nhận sẵn sàng train.

**Bước tiếp:** triển khai diagnostic + sửa setup trước, chạy CPU/CI, push `exp/q1-obs-erf`; chạy Part A; chỉ mở Stage-3 khi JSON vượt toàn bộ gate và budget thực cho phép. Novelty/venue vẫn chưa gán band.

Đã kiểm · Chưa kiểm · Bước tiếp