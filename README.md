# batteryswap-lab

Mô phỏng chính xác quy mô nhỏ cơ chế **dự đoán thời gian chờ học được
tại trạm đổi pin** của Nguyen, Chung, Tran & Nguyen-Ngoc, *Learned wait
predictions at battery swap stations: online updating helps riders
while nightly retraining harms them*
([arXiv:2612.31238v1](https://arxiv.org/abs/2612.31238v1), nộp
18/12/2026). Đã đọc toàn văn HTML §1–4 + Supplementary S1–S6. Số liệu
mạng đường Hà Nội của bài báo (20 tủ, 130–280 người lái, access cost
từng chính sách) là số tác giả công bố, **chưa tự tái lập** ở đây —
lab này kiểm chứng cơ chế bằng số hữu tỉ chính xác (`Fraction`, thư
viện chuẩn thuần) trên analogue 2–3 tủ, khai báo rõ ở từng bảng.

Analogue: mỗi tủ có số pin nguyên, pin cạn sạc lại sau thời gian cố
định, hàng chờ FIFO; người lái quyết định theo lô (cùng thời điểm =
cùng display/dự đoán, nguồn gốc của herding), đi tới tủ, chờ nếu hết
pin. Display trễ τ phút; app dự đoán chờ từ display trễ và chọn tủ
min(travel + predicted wait). Predictor tuyến tính của bài báo
`x = (1, s, u, s·u)` khởi tạo tương đương stock rule, cập nhật NLMS
α = 1/20 online, hoặc ridge λ = 1 mỗi đêm trên dữ liệu ngày trước với
blend ω; predictor bảng (tabular) theo số pin hiển thị là analogue
giàu đặc trưng kiểu neural network. Kịch bản chính: 2 tủ cap 4+4,
sạc 60 phút, travel 5/12 phút, 16 người lái theo lô 4, delay 15.

## Phát hiện chính

- **Chu kỳ 2 ngày chính xác tuyệt đối**: retrain mỗi đêm chỉ trên ngày
  trước (ω = 1) cho chi phí luân phiên đúng 33,5 / 80,0 phút/người
  không suy giảm, cả predictor tuyến tính lẫn tabular, và cả ở 3 tủ
  (55 / 151). Ngày xấu bằng đúng chi phí **không thông tin** (80,0) —
  tệ hơn stock rule trễ 33,5 — khớp khẳng định trung tâm của bài báo
  ở dạng sắc nét nhất.
- **Cơ chế đổi dấu display effect**: hiệu ứng display của predictor
  tuyến tính (ban đầu −20,0) luân phiên đúng +11,5 / −74,4 sau mỗi
  đêm retrain: ngày "tránh tủ hiển thị đầy" rồi ngày "tin display quá
  mức", lặp vô hạn. Online thì hiệu ứng co dần (−20 → −8,8) đúng
  hướng bài báo đo (−26,7 → −6,6) trước khi trôi lại ở quy mô đồ chơi.
- **Blend chỉ giãn chu kỳ ở quy mô này**: ω = 0,3 (mức bài báo gỡ
  được chu kỳ trên mạng đường) ở đây chỉ đổi chu kỳ 2 ngày thành
  3 ngày (33,5, 33,5, 80 lặp lại); ω càng nhỏ ngày xấu càng thưa
  (7 → 2 ngày xấu/14 khi ω 1 → 0,05) nhưng không biến mất trong
  chân trời đo — damping cần đủ mạnh so với độ lợi vòng phản hồi.
  Ngược lại **cumulative** (fit trên mọi ngày đã qua) phá chu kỳ sau
  đúng một ngày xấu rồi ổn định 33,5.
- **Online tabular ổn định và thắng stock rule**: sau ngày đầu
  44,2 → 33,5 bền vững ở kịch bản lô; ở kịch bản tuần tự delay 30,
  31,7 so stock 38,1 (5 ngày cuối). Nhưng **linear online sụp tạm
  thời**: α = 0,05 cho 6 ngày liên tiếp ở mức không-thông-tin 80,0
  rồi mới hồi phục; α nhỏ (0,01–0,02) sụp muộn nhưng không hồi trong
  14 ngày, α lớn (0,1–0,2) sụp ngay rồi hồi nhanh — analogue của
  linear online bất ổn khi quá tải trong bài báo, trong khi predictor
  giàu đặc trưng (tabular/NN) giữ ổn định.
- **Đặc trưng giàu cứu ở delay cực đoan**: delay 45 (display không
  làm mới trong ngày), predictor chỉ theo số pin hiển thị — kể cả
  per-cabinet hay time-bucket riêng lẻ — kẹt vĩnh viễn ở 80,0; kết
  hợp per-cabinet + time-bucket thoát ra và nightly đạt đúng mức
  oracle 28,5. Không phân biệt được tủ/thời điểm thì không học được
  gì, bất kể lịch cập nhật.
- **Adoption: lõm cục bộ quanh một nửa** — tabular app,
  người không dùng theo stock rule trễ: chi phí người dùng app
  5,0 (20%, ít người chiếm tủ gần) → 20,9 (40%) → **19,1 tại 50%**
  → 31,7 (100%): tại một nửa adoption người dùng app rẻ hơn hẳn khi
  ai cũng dùng, cùng dấu hiệu minority-game bài báo đo (11,0 tại 50%
  so 12,6 tại 100%); người không dùng bị
  hại ở mọi mức adoption đo được (38,1 → 46,4–58,4) vì app chiếm tủ
  tốt trước — ở analogue này ngoại ứng âm không đảo dấu như mạng
  đường. Linear app thì adoption cao còn hại cả hệ (47,9 tại 100%).
- **Số tươi có thể hại**: stock rule trên số hiện tại (τ = 0) tốn
  39,25 so display trễ 33,5 ở kịch bản lô, và thua ở hầu hết mức tải
  tuần tự (delay 20: 42,0 so 29,65 tại 20 người) — herding trên cùng
  một tín hiệu tươi mạnh hơn hại của độ trễ; chỉ khi tải thấp số
  tươi mới thắng (7,62 so 8,50). ETA trễ ngang stock ở kịch bản lô
  nhưng tệ hơn khi delay lớn.
- **Tải và delay**: nightly-linear tệ dần theo delay (26,4 tại τ = 0
  → 68,4 tại τ = 60, 5 ngày cuối) trong khi tabular-online gần như
  phẳng tới τ = 60; ở tải cực cao (32 người) mọi chính sách hội tụ
  về cùng mức bão hoà ~73, học không còn đất diễn. Oracle/DP tối ưu
  28,5 ở kịch bản chính — khe còn lại là giá của thông tin trễ +
  quyết định phi tập trung.
- **Kiên nhẫn/bỏ hàng**: patience hữu hạn làm stock rule tệ hơn
  (33,5 → 41,25–49,0 tùy θ) ở analogue 2 tủ vì bỏ hàng là đi lại
  quãng đường đã trả; nhãn huấn luyện θ + ℓ = 12 phút của bài báo
  được cài đúng và kiểm bằng test.
- **Liệt kê chính xác**: kỳ vọng trên toàn bộ 1024 mẫu gốc người lái
  (gần A/gần B): oracle 9,77 < số hiện tại 11,18 < ETA 11,66 <
  tabular 11,76 < stock trễ 12,11 < không thông tin 12,54 — thứ hạng
  đổi theo hình học nhu cầu, không cố định.

## Chạy

```bash
python3 -m unittest discover -s tests        # 27 test
python3 benchmarks/bench_batteryswap.py      # 15 bảng, ~10 giây
```

## English summary

Exact small-scale laboratory for learned wait predictions at battery
swap stations (arXiv:2612.31238). Two-to-three cabinets, integer
batteries, FIFO queues, batch decisions on a delayed display, all
costs exact `Fraction`s. Nightly retraining on the previous day alone
produces a mathematically exact two-day cycle (33.5 / 80.0 minutes,
the bad day equalling no information), driven by the display effect
flipping sign (+11.5 / −74.4). Blending only stretches the cycle at
this scale, cumulative fitting breaks it, tabular online updating is
stable and beats the delayed stock rule, linear online updating
collapses temporarily, richer features (per-cabinet + time bucket)
escape extreme delay to oracle level, and app users at 50% adoption beat
100% adoption (minority-game dip). Pure standard library; 27 tests, 15 benchmark tables.
