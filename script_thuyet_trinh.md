# Kịch bản thuyết trình: Dự đoán tái nhập viện của bệnh nhân đái tháo đường

- **Đơn vị:** Khoa Điện - Điện tử, Trường Đại học Bách khoa TP.HCM (HCMUT)
- **Môn học:** Máy học cơ bản và ứng dụng
- **Nhóm thực hiện:** Tổ 10 - Nhóm L01
- **Giảng viên hướng dẫn:** PhD. Võ Tuấn Kiệt
- **Thành viên:**
  - Hồ Bá Chiến – 2310346
  - Trịnh Hoàng Dũng – 2310575
  - Phạm Lê Minh Sơn – 2312977

---

## Tổng quan phân công & thời lượng (~15 phút)

| Thứ tự | Thành viên | Phạm vi trình bày | Slide | Thời lượng |
| :--- | :--- | :--- | :---: | :---: |
| **Người 1** | **Trịnh Hoàng Dũng** (2310575) | Mở đầu, Đặt vấn đề, Dữ liệu, Tiền xử lý (One-Hot, PCA) & **Bài toán đa lớp (k-NN, Softmax)** | 1 – 6 | ~5 phút |
| **Người 2** | **Phạm Lê Minh Sơn** (2312977) | Các mô hình phân loại (DT, RF, MLP, Ensemble) & **Bài toán nhị phân (ROC, AUC, Confusion Matrix)** | 7 – 11 | ~5 phút |
| **Người 3** | **Hồ Bá Chiến** (2310346) | **Class Imbalance, Ngưỡng quyết định, RF trên One-Hot (bỏ PCA), Feature Importance** & Kết luận | 12 – 16 | ~5 phút |

> *Mẹo co giãn thời gian:* Nếu buổi báo cáo chỉ cho **10 phút**, mỗi người bỏ qua phần đọc chi tiết từng con số phụ trong bảng, giữ lại đúng 1–2 số liệu mũi nhọn mỗi slide và bỏ bớt phần đọc chi tiết trọng số Ensemble (Slide 9–10).

---

## PHẦN 1: TRỊNH HOÀNG DŨNG (~5 phút | Slide 1 – 6)

### Slide 1: Trang bìa & Giới thiệu nhóm *(~20 giây)*

- **Hiển thị trên slide:** Tên đề tài, Khoa Điện – Điện tử (HCMUT), môn Máy học cơ bản và ứng dụng, GVHD: PhD. Võ Tuấn Kiệt, Tổ 10 – Nhóm L01 (Hồ Bá Chiến, Trịnh Hoàng Dũng, Phạm Lê Minh Sơn), logo `hinh/logo_bk.png`.
- **Lời nói:**
  > "Em xin kính chào thầy Võ Tuấn Kiệt và các bạn. Chúng em đại diện cho **Tổ 10, nhóm L01** gồm ba thành viên: Hồ Bá Chiến, Phạm Lê Minh Sơn và em là Trịnh Hoàng Dũng. Hôm nay, nhóm em xin trình bày báo cáo bài tập lớn với đề tài: **'Dự đoán tái nhập viện của bệnh nhân đái tháo đường bằng các mô hình học máy'**."

### Slide 2: Đặt vấn đề, Mục tiêu & Nghiên cứu liên quan *(~50 giây)*

- **Hiển thị trên slide:**
  - Thực trạng y tế: Tái nhập viện trong 30 ngày → tăng chi phí, quá tải bệnh viện.
  - 2 bài toán: **Đa lớp** (`<30`, `>30`, `NO`) và **Nhị phân** (`Readmitted` vs `Not readmitted`).
  - Tham chiếu chính: Strack et al. (2014) & Wang (Stanford CS229 — đạt 38–40% đa lớp, 60–63% nhị phân).
  - Hướng giải quyết của nhóm: giữ nhãn `<30`, đánh giá bằng Macro-F1 & AUC, kiểm chứng giới hạn PCA và phân tích khả năng diễn giải.
- **Lời nói:**
  > "Đái tháo đường là bệnh mạn tính cần theo dõi liên tục. Trên thực tế, rất nhiều bệnh nhân sau khi xuất viện phải nhập viện trở lại trong vòng 30 ngày do điều trị chưa ổn định hoặc thiếu chăm sóc hậu xuất viện. Nếu mô hình học máy giúp bệnh viện nhận diện sớm nhóm nguy cơ cao này ngay lúc xuất viện, nguồn lực theo dõi và tái khám sẽ được ưu tiên hiệu quả hơn.
  >
  > Từ bài toán đó, nhóm xây dựng hai bài toán song song trên bộ dữ liệu 130 bệnh viện Hoa Kỳ: bài toán **đa lớp** gồm 3 nhãn `<30`, `>30` và `NO` — trong đó trọng tâm là nhóm `<30` — và bài toán **nhị phân** phân biệt có tái nhập viện hay không.
  >
  > Qua khảo sát các nghiên cứu trước — đặc biệt là báo cáo của Wang tại Stanford CS229 trên cùng bộ dữ liệu này — nhóm nhận thấy hai khoảng trống lớn: thứ nhất là dữ liệu mất cân bằng khiến Accuracy đơn thuần dễ gây hiểu nhầm; thứ hai là việc dùng PCA nén từ hơn 2.000 chiều xuống 60 chiều làm mất khả năng diễn giải. Do đó, nhóm em không chỉ tái hiện pipeline chuẩn mà còn đánh giá sâu bằng Macro-F1, AUC, và đặc biệt là kiểm chứng tác động thật sự của bước PCA."

### Slide 3: Mô tả dữ liệu gốc & Quy trình tiền xử lý (Bước 01 – 04) *(~1 phút)*

- **Hiển thị trên slide:**
  - Dữ liệu gốc: **101.766 lượt nhập viện**, **71.518 bệnh nhân**, **50 cột** (9 nhóm thuộc tính).
  - Lưu đồ thu gọn kích thước:
    - Bỏ 3 định danh (`encounter_id`, `patient_nbr`, `payer_code`) → 47 cột.
    - Bỏ 3 cột khuyết >50% (`weight` 96,86%, `max_glu_serum` 94,75%, `A1Cresult` 83,28%) → 44 cột.
    - Xóa **1.522 dòng** khuyết chẩn đoán <2% (`diag_1..3`) → **100.244 dòng**.
  - Chia tập: `StratifiedGroupKFold` theo `patient_nbr` → **Train 79.726** / **Test 20.518** (chống data leakage).
  - Nhãn mất cân bằng: `NO` 53,23% | `>30` 35,30% | `<30` **11,47%** (tập test).
- **Lời nói:**
  > "Bộ dữ liệu gốc gồm **101.766 lượt nhập viện** của **71.518 bệnh nhân** với 50 thuộc tính, chứa đầy đủ thông tin nhân khẩu học, lịch sử nhập viện, xét nghiệm, mã chẩn đoán ICD-9 và 23 loại thuốc điều trị.
  >
  > Dữ liệu lâm sàng thô có 4 thách thức lớn: giá trị khuyết rất cao, biến phân loại bậc cao như mã chẩn đoán ICD-9 có hơn 700 giá trị khác nhau mỗi cột, mất cân bằng lớp khi nhóm `<30` chỉ chiếm hơn **11%**, và một bệnh nhân có thể xuất hiện ở nhiều dòng.
  >
  > Quy trình làm sạch của nhóm gồm: bỏ 3 cột định danh không mang ý nghĩa lâm sàng, bỏ 3 cột khuyết trên 50% là cân nặng, đường huyết tối đa và A1C, giữ lại `medical_specialty` ở sát ngưỡng 49% để coi khuyết là một nhãn riêng, và loại bỏ 1.522 dòng khuyết ở 3 cột chẩn đoán — còn **100.244 dòng**.
  >
  > Một điểm kỹ thuật nhóm rất chú trọng là khi chia train/test 80/20, nhóm dùng **`StratifiedGroupKFold` nhóm theo mã bệnh nhân `patient_nbr`** và kiểm chứng bằng `assert`. Nhờ đó, cùng một bệnh nhân tuyệt đối không xuất hiện ở cả tập train và tập test, ngăn chặn hoàn toàn data leakage."

### Slide 4: Mã hóa One-Hot & Phân tích nút thắt PCA (Bước 04 – 06) *(~1 phút)*

- **Hiển thị trên slide:**
  - One-Hot (fit trên train, `handle_unknown="ignore"`): 8 biến số + 35 biến phân loại → **2.396 cột thưa** (riêng `diag_1..3` chiếm **2.174 cột ≈ 91%**).
  - PCA 60 thành phần trên *correlation matrix* (bỏ 2 cột hằng số `examide_No`, `citoglipton_No` → chạy trên 2.394 chiều).
  - Hình: `hinh/eigenvalues.png` (Scree plot và phương sai tích lũy).
  - Con số nhấn mạnh: **60 PC chỉ giữ 5,55% tổng phương sai** (cần 1.662 PC cho 80%, 2.115 PC cho 95%).
- **Lời nói:**
  > "Tiếp theo, để các mô hình dựa trên khoảng cách và tuyến tính hiểu được biến phân loại, nhóm áp dụng One-Hot Encoding — chỉ fit trên tập train — biến dữ liệu thành ma trận thưa **2.396 cột**, trong đó riêng 3 cột mã bệnh ICD-9 đã chiếm tới **91%** số chiều.
  >
  > Ở không gian hơn 2.000 chiều, khoảng cách Euclid mất ý nghĩa và k-NN chạy rất chậm, nên nhóm giảm chiều bằng **PCA còn 60 thành phần** trên ma trận tương quan, sau khi bỏ 2 cột hằng số có phương sai bằng 0.
  >
  > Tuy nhiên, biểu đồ Scree plot cho thấy một phát hiện cực kỳ đáng chú ý: **60 thành phần chính đầu tiên chỉ giải thích vỏn vẹn 5,55% tổng phương sai**, và phải cần tới **2.115 trên 2.394 thành phần** mới đạt mốc 95%. Nguyên nhân toán học rất rõ: khi chuẩn hóa trên ma trận tương quan, các mã ICD-9 hiếm vốn có phương sai rất nhỏ bị khuếch đại lên phương sai bằng 1, ngang hàng với các cột phổ biến, khiến phương sai bị dàn trải đều trên hàng nghìn chiều. Dù 5 thành phần đầu vẫn phản ánh khá rõ một số trục lâm sàng như thay đổi thuốc hay nhập viện cấp cứu, phần lớn thông tin đã bị nén mất — và lát nữa bạn Chiến sẽ chứng minh trực tiếp hậu quả của nút thắt này."

### Slide 5: Bài toán đa lớp — Cài đặt k-NN & Softmax Regression *(~40 giây)*

- **Hiển thị trên slide:**
  - Giao thức thực nghiệm: tách 20% train làm validation (`random_state=42`), chọn siêu tham số theo **Macro-F1**, đánh giá trên test 1 lần duy nhất.
  - 2 mô hình tự cài bằng **NumPy**:
    - **k-NN:** khoảng cách Euclid, majority voting, quét `k ∈ {1, 3, ..., 51}` (26 giá trị).
    - **Softmax Regression:** Cross-Entropy + L2, full-batch Gradient Descent 500 vòng, quét learning rate `∈ {0,001; 0,01; 0,1; 0,5}` & `λ ∈ {0; 0,001; 0,01}` (12 cấu hình).
  - Thiết kế thí nghiệm đối chứng: chạy cả hai trên **60 PC chưa scale** vs **60 PC đã scale (`StandardScaler`)**.
- **Lời nói:**
  > "Chuyển sang bài toán đa lớp trên 60 thành phần PCA, nhóm tự cài đặt hai mô hình kinh điển bằng NumPy là **k-NN** và **Softmax Regression**. Với mỗi mô hình, nhóm tách 20% tập train làm validation để chọn siêu tham số tối ưu theo **Macro-F1** thay vì Accuracy, rồi mới huấn luyện lại trên toàn bộ train và đánh giá đúng một lần trên tập test.
  >
  > Ngoài ra, nhóm chạy song song trên hai phiên bản: **PCA chưa scale** — giữ nguyên thứ bậc phương sai theo trị riêng — và **PCA đã scale** bằng `StandardScaler` để kiểm tra xem việc đưa mọi chiều về cùng phương sai có giúp ích hay không."

### Slide 6: Kết quả đa lớp & Confusion Matrix *(~1 phút 10 giây)*

- **Hiển thị trên slide:**
  - Bảng tóm tắt kết quả test (`y_multi`):

| Mô hình | Dữ liệu | Hyperparameter | Test Accuracy | Macro-F1 | F1 `<30` | Recall `<30` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **k-NN** | Chưa scale | `k = 5` | 0,4860 | **0,3807** | **0,1327** | **10,8%** (253/2.353) |
| **k-NN** | Đã scale | `k = 9` | 0,5105 | 0,3718 | 0,0768 | 4,9% (115/2.353) |
| **Softmax** | Chưa scale | `lr = 0,001; λ = 0,001` | 0,5337 | 0,3595 | 0,0017 | 0,1% (2/2.353) |
| **Softmax** | Đã scale | `lr = 0,5; λ = 0` | **0,5505** | 0,3323 | 0,0008 | **0,0%** (1/2.353; chỉ đoán `<30` **2 lần**) |
| *Mốc luôn đoán `NO`* | – | – | *0,5323* | *0,2316* | *0* | *0%* |

  - Hình: `hinh/confusion_matrices.png` (Confusion matrix trên tập test).
- **Lời nói:**
  > "Kết quả trên 20.518 mẫu test ở slide này mang lại một bài học rất trực quan: **Accuracy cao hơn hoàn toàn không đồng nghĩa với mô hình tốt hơn**.
  >
  > Nhìn vào bảng, **Softmax đã scale** đạt Accuracy cao nhất ở mức **55,05%**, nhưng thực ra chỉ hơn mốc 'nhắm mắt đoán toàn `NO`' có 1,8 điểm phần trăm. Nhìn vào Confusion Matrix phía dưới sẽ thấy ngay lý do: mô hình đoán `NO` cho tới **83,1%** tập test (17.052/20.518 mẫu) và chỉ đoán lớp `<30` vỏn vẹn **2 lần**, tức gần như bỏ hoàn toàn nhóm bệnh nhân nguy cơ cao nhất!
  >
  > Ngược lại, **k-NN chưa scale** với `k = 5` có Accuracy thấp hơn mốc đoán `NO`, nhưng lại đạt **Macro-F1 cao nhất (0,3807)** và phát hiện được **10,8%** các ca `<30`.
  >
  > Một điểm thú vị nữa là việc **scale sau PCA đều làm tăng Accuracy nhưng giảm Macro-F1** ở cả hai mô hình: với k-NN, scale làm các thành phần PCA cuối nhiều nhiễu có trọng số ngang các thành phần đầu và đẩy `k` từ 5 lên 9; còn với Softmax, scale giúp hội tụ sâu hơn với learning rate lớn nhưng hội tụ sâu lại càng đẩy mô hình tối ưu về lớp đa số `NO`.
  >
  > *(Chuyển mic)* Vậy nếu chúng ta sử dụng các mô hình phi tuyến mạnh hơn như cây quyết định, rừng ngẫu nhiên, mạng nơ-ron MLP và kết hợp Ensemble — đặc biệt khi chuyển sang bài toán nhị phân — thì hiệu năng sẽ cải thiện ra sao? Em xin mời bạn **Minh Sơn** tiếp tục phần trình bày."

---

## PHẦN 2: PHẠM LÊ MINH SƠN (~5 phút | Slide 7 – 11)

### Slide 7: Mô hình cây — Decision Tree & Random Forest *(~1 phút)*

- **Hiển thị trên slide:**
  - **Decision Tree** (`gini`, quét 60 cấu hình: `max_depth` 2–20 & `None`, `min_samples_leaf ∈ {1, 20, 100}`):
    - `y_multi`: `max_depth = 20, min_samples_leaf = 1` → Test Acc 0,4703 | Macro-F1 **0,3662**.
    - `y_bin`: **`max_depth = 8, min_samples_leaf = 100`** → Val AUC 0,6162 | Test AUC **0,6140** (nếu không giới hạn độ sâu và `min_samples_leaf = 1`, Val AUC tụt còn 0,5430 → overfit rõ).
  - **Random Forest** (`max_features = "sqrt"`, quét 32 cấu hình: 50–400 cây × 8 mức depth):
    - `y_multi`: 50 cây, `max_depth = None` → Test Acc 0,5492 | Macro-F1 **0,3587**.
    - `y_bin`: **400 cây, `max_depth = 20`** → Val AUC 0,6542 | Test AUC **0,6537** (**+0,04 AUC** so với DT).
- **Lời nói:**
  > "Cảm ơn phần trình bày của bạn Dũng. Tiếp theo, em xin trình bày nhóm mô hình phi tuyến gồm Decision Tree, Random Forest, MLP và Aggregate Ensemble, đồng thời đi sâu vào kết quả bài toán nhị phân.
  >
  > Trước hết với **Decision Tree**, nhóm quét 60 cấu hình trên 60 thành phần PCA chưa scale — vì mô hình cây bất biến với phép co giãn từng cột. Trên bài toán nhị phân, hiện tượng overfitting thể hiện rất rõ: nếu để cây mọc tự do không giới hạn độ sâu và `min_samples_leaf = 1`, điểm train gần như đạt 1 nhưng AUC validation tụt mạnh xuống chỉ còn **0,5430**. Khi giới hạn `max_depth = 8` và `min_samples_leaf = 100`, cây đạt tối ưu với **Test AUC 0,6140**.
  >
  > Để khắc phục phương sai cao của một cây đơn lẻ, nhóm dùng **Random Forest** kết hợp bagging và chọn ngẫu nhiên `√d` đặc trưng tại mỗi nút. Trên bài toán nhị phân, việc tăng từ 50 lên **400 cây** giúp giảm phương sai rõ rệt, cho phép cây mọc sâu tới **`max_depth = 20`** mà không bị overfit, đẩy Test AUC lên **0,6537** — tăng hẳn **0,04 AUC** so với Decision Tree. Tuy nhiên trên bài toán đa lớp, cả DT và RF vẫn vướng trần Macro-F1 quanh mốc **0,36** do rất khó nhận diện lớp `<30`."

### Slide 8: Mạng nơ-ron MLP 120-60-20 & Regularization *(~1 phút)*

- **Hiển thị trên slide:**
  - Kiến trúc hình phễu theo bài báo tham khảo: `Input (60 đã scale) → Dense(120, ReLU) → Dense(60, ReLU) → Dense(20, ReLU) → Softmax / Sigmoid`.
  - Tối ưu **Adam** (`max_iter = 300`), chống overfit bằng **L2 (`alpha`)** + **Early Stopping** (10% validation nội bộ, `n_iter_no_change = 10`, khôi phục trọng số tốt nhất).
  - Cấu hình tối ưu (quét 12 cấu hình: `alpha ∈ {1e-5..1}`, `learning_rate_init ∈ {1e-3, 1e-2}`):
    - `y_multi`: `alpha = 0,0001, lr = 0,01` (25 epoch) → Test Acc **0,5647** (cao nhất đa lớp), Macro-F1 **0,3591**.
    - `y_bin`: **`alpha = 0,1, lr = 0,001`** (28 epoch) → Test Acc **0,6212**, Test AUC **0,6683**.
  - Hai hình đặt cạnh nhau: `hinh/mlp_alpha_curve.png` và `hinh/mlp_loss.png`.
- **Lời nói:**
  > "Mô hình tiếp theo là mạng nơ-ron **MLP** với kiến trúc phễu **120 – 60 – 20** nơ-ron ẩn, dùng hàm kích hoạt ReLU và bộ tối ưu Adam, nhằm khai thác các tương tác phi tuyến phức tạp hơn giữa các thành phần chính.
  >
  > Do `MLPClassifier` trong scikit-learn không hỗ trợ Dropout hay BatchNorm, nhóm kiểm soát overfitting bằng hai cơ chế kết hợp: phạt **L2 (`alpha`)** trên không gian trọng số và **Early Stopping** với patience 10 epoch theo thời gian huấn luyện.
  >
  > Nhìn vào đồ thị bên trái, khi tăng `alpha` lên mức 1, cả điểm train và validation đều giảm sâu do underfitting; mức tối ưu cho bài toán nhị phân rơi vào **`alpha = 0,1` và `lr = 0,001`**, dừng sớm ở epoch 28 như hình bên phải. Trên tập test, MLP đạt **Accuracy 62,12%** và **AUC 0,6683**, dẫn đầu toàn bộ các mô hình đơn lẻ. Còn trên đa lớp, dù MLP đạt Accuracy cao nhất là **56,47%**, Macro-F1 vẫn chỉ ở mức **0,3591**, ngang với Random Forest và Softmax."

### Slide 9: Aggregate Ensemble theo trọng số AUC-ROC *(~50 giây)*

- **Hiển thị trên slide:**
  - Công thức: `w_i = AUC_i / Σ AUC_j`, `p_ens(x) = Σ w_i · p_i(x)` (AUC tính **trên validation** để tránh data leakage; dự đoán lớp 1 khi `p_ens ≥ 0,5`).
  - Bảng trọng số 4 thành viên & so sánh 3 cách đặt trọng số trên test:

| Thành viên | AUC validation | `w` theo AUC | `w` đều | `w` theo `AUC - 0,5` |
| :--- | :---: | :---: | :---: | :---: |
| **DT** | 0,6162 | 0,2395 | 0,2500 | 0,2028 |
| **RF** | 0,6542 | 0,2543 | 0,2500 | 0,2693 |
| **MLP** | 0,6706 | 0,2607 | 0,2500 | 0,2979 |
| **LR** | 0,6317 | 0,2456 | 0,2500 | 0,2300 |

  - So sánh Test AUC 3 biến thể: `w ∝ AUC` (**0,6644**) | Trung bình đều (**0,6639**) | `w ∝ AUC - 0,5` (**0,6662**).
- **Lời nói:**
  > "Tiếp theo, lấy cảm hứng từ nghiên cứu của Hasan và cộng sự (2020), nhóm xây dựng **Aggregate Ensemble** cho bài toán nhị phân bằng cách lấy trung bình có trọng số xác suất dự đoán của 4 mô hình đa dạng: Decision Tree, Random Forest, Logistic Regression và MLP. Lưu ý là toàn bộ trọng số đều được tính từ **AUC trên cùng một tập validation chung**, tuyệt đối không dùng tập test để tránh data leakage.
  >
  > Tuy nhiên, một điểm lý thuyết rất đáng lưu ý hiện ra ngay trên bảng trọng số: vì AUC của 4 mô hình nằm trong khoảng khá hẹp từ 0,616 đến 0,671, công thức `w_i ∝ AUC_i` cho ra trọng số gần như đều nhau, chỉ dao động từ **0,24 đến 0,26**. Nhóm đã kiểm chứng thêm biến thể **`w_i ∝ AUC_i - 0,5`** — chỉ tính phần hơn đoán ngẫu nhiên — để tách biệt trọng số rõ hơn, đẩy MLP lên gần 30% và hạ DT xuống 20%. Kết quả AUC tăng nhẹ từ **0,6644 lên 0,6662**, nhưng vẫn thấp hơn một chút so với MLP đứng một mình."

### Slide 10: Bảng tổng hợp bài toán nhị phân & Đường cong ROC *(~1 phút 10 giây)*

- **Hiển thị trên slide:**
  - Bảng kết quả trên tập test (20.518 mẫu, ngưỡng `t = 0,5`; mốc đoán lớp đa số: Accuracy = 0,5323):

| Mô hình | Test Accuracy | AUC-ROC | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MLP** | **0,6212** | **0,6683** | 0,5950 | **0,5950** | **0,5950** |
| **Ensemble (`w ∝ AUC`)** | 0,6192 | 0,6644 | **0,6095** | 0,5171 | 0,5595 |
| **Random Forest** | 0,6085 | 0,6537 | 0,6010 | 0,4848 | 0,5367 |
| **Logistic Regression** | 0,5992 | 0,6344 | 0,5913 | 0,4631 | 0,5194 |
| **Decision Tree** | 0,5876 | 0,6140 | 0,5652 | 0,5119 | 0,5372 |

  - Hình: `hinh/roc_curves.png` (Đường cong ROC trên tập test).
- **Lời nói:**
  > "Đây là bức tranh tổng hợp toàn bộ 5 mô hình trên bài toán nhị phân. Có 3 kết quả chính nổi bật:
  >
  > Thứ nhất, **cả 5 mô hình đều vượt rõ rệt mốc đoán lớp đa số (53,23%)**, đạt Accuracy từ **58,8% đến 62,1%** — khớp rất sát với khoảng 59–63% mà báo cáo Stanford CS229 từng công bố.
  >
  > Thứ hai, thứ hạng theo Accuracy và theo AUC hoàn toàn trùng khớp: **MLP dẫn đầu (AUC 0,6683)**, kế đến là **Ensemble (0,6644)**, Random Forest, Logistic Regression và thấp nhất là Decision Tree. Trên biểu đồ ROC, hai đường của MLP và Ensemble gần như chồng khít và nằm trên các đường còn lại ở hầu hết mọi ngưỡng.
  >
  > Thứ ba, lý do Ensemble không vượt được MLP đơn lẻ là do hiệu ứng pha loãng: trọng số quá gần nhau khiến mô hình yếu hơn như Decision Tree hay Logistic Regression kéo tụt dự đoán của MLP xuống, dù Ensemble vẫn vượt trội cả ba thành viên còn lại."

### Slide 11: Confusion Matrix nhị phân & Câu hỏi mở *(~1 phút)*

- **Hiển thị trên slide:**
  - Hình: `hinh/confusion_binary.png` (Confusion matrix nhị phân).
  - Điểm nhấn:
    - MLP phát hiện được nhiều ca tái nhập viện nhất (**Recall 59,5%**, đổi lại 35,6% cảnh báo nhầm).
    - RF & LR bảo thủ hơn (Recall chỉ 48,5% và 46,3%).
    - **Nghịch lý quan trọng:** Từ DT đơn giản đến MLP sâu, khoảng cách AUC tối đa chỉ là **0,054**.
- **Lời nói:**
  > "Nhìn sâu hơn vào Confusion Matrix nhị phân ở ngưỡng mặc định 0,5: **MLP** là mô hình bắt được nhiều ca tái nhập viện nhất với **Recall đạt 59,5%**, đổi lại dự đoán nhầm 35,6% ca không tái nhập viện. Trong khi đó, Random Forest và Logistic Regression thiên về phương án an toàn là đoán 'không tái nhập viện', nên Recall chỉ quanh 46–48%, còn Ensemble lại có Precision cao nhất là 60,95%.
  >
  > Tuy nhiên, nhìn toàn cục từ đầu đến giờ, có một dấu hỏi rất lớn: dù chúng ta đã đi từ mô hình tuyến tính, cây đơn, rừng 400 cây cho tới mạng nơ-ron sâu và Ensemble, khoảng cách AUC giữa mô hình yếu nhất và mạnh nhất chỉ vỏn vẹn **0,054**, còn lớp `<30` vẫn gần như chưa được phát hiện. Điều này chứng tỏ nút thắt không nằm ở việc chọn thuật toán phức tạp hơn, mà nằm ở **mất cân bằng lớp** và ở **bước giảm chiều PCA**.
  >
  > *(Chuyển mic)* Để kiểm chứng trực tiếp những giả thuyết này và tìm ra yếu tố lâm sàng nào thực sự quyết định nguy cơ tái nhập viện, em xin mời bạn **Bá Chiến** trình bày phần cuối cùng."

---

## PHẦN 3: HỒ BÁ CHIẾN (~5 phút | Slide 12 – 16)

### Slide 12: Kiểm chứng nút thắt #1 — Class Imbalance trên bài toán đa lớp *(~55 giây)*

- **Hiển thị trên slide:**
  - Thí nghiệm trên Random Forest đa lớp (50 cây, `max_depth = None`, 60 PC):

| Mô hình | Accuracy | Macro-F1 | Recall `<30` | Recall `>30` | Recall `NO` | Số lần đoán `<30` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| RF không `class_weight` | 0,5492 | **0,3587** | 0,0076 (0,76%) | 0,3305 | 0,8108 | 59 / 2.353 |
| RF `class_weight="balanced"` | 0,5502 | 0,3542 | 0,0089 (0,89%) | 0,2993 | 0,8331 | **59 / 2.353** |
| *Mốc: luôn đoán `NO`* | *0,5323* | *0,2316* | *0,0000* | *0,0000* | *1,0000* | *0 / 2.353* |

- **Lời nói:**
  > "Cảm ơn bạn Sơn. Ở phần cuối này, em xin trình bày 3 thí nghiệm kiểm chứng chuyên sâu để giải mã các giới hạn vừa nêu, cùng với phân tích Feature Importance và tổng kết bài toán.
  >
  > Thí nghiệm đầu tiên nhắm vào vấn đề **mất cân bằng lớp** ở bài toán đa lớp, nơi nhóm `<30` chỉ chiếm hơn 11%. Nhóm thử bật **`class_weight="balanced"`** trên Random Forest với kỳ vọng phạt nặng hơn khi bỏ sót lớp thiểu số.
  >
  > Nhưng kết quả lại khá bất ngờ: việc thêm trọng số lớp **hầu như không cải thiện gì** — Recall của lớp `<30` chỉ nhích từ **0,76% lên 0,89%**, số lần mô hình dám dự đoán `<30` vẫn giữ nguyên ở con số **59 trên 2.353 ca thật**, thậm chí Macro-F1 còn giảm nhẹ từ 0,3587 xuống 0,3542.
  >
  > Lý giải cho hiện tượng này là do cấu hình rừng đang để `max_depth = None`, các cây mọc rất sâu và khớp sát dữ liệu train nên trọng số lớp ít làm thay đổi quyết định ở các nút lá. Như vậy, chỉ dùng `class_weight` đơn thuần là chưa đủ — cần kết hợp giới hạn độ sâu hoặc kỹ thuật lấy mẫu lại."

### Slide 13: Bài toán ngưỡng quyết định trên nhãn nhị phân *(~50 giây)*

- **Hiển thị trên slide:**
  - Random Forest PCA (400 cây, `max_depth = 20`), AUC cố định = **0,6537**:

| Ngưỡng | Accuracy | Precision | Recall | F1 | AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Ngưỡng mặc định (`t = 0,50`) | **0,6085** | **0,6010** | 0,4848 | 0,5367 | 0,6537 |
| Ngưỡng chọn trên validation (`t = 0,32`) | 0,5277 | 0,4974 | **0,9408** | **0,6507** | 0,6537 |

  - Thông điệp cốt lõi: Chọn ngưỡng phải theo **chi phí lâm sàng** (bỏ sót ca vs cảnh báo nhầm), không mù quáng theo F1.
- **Lời nói:**
  > "Sang thí nghiệm thứ hai trên bài toán nhị phân, nhóm kiểm tra tác động của việc **điều chỉnh ngưỡng quyết định** trên xác suất của Random Forest. Thay vì giữ ngưỡng mặc định 0,50, nhóm chọn ngưỡng tối ưu F1 trên validation và thu được **`t = 0,32`**.
  >
  > Ngay lập tức, **Recall tăng vọt từ 48,5% lên 94,1%** và F1 tăng từ 0,537 lên 0,651 — nhưng cái giá phải trả là **Precision tụt xuống dưới 50%** và Accuracy giảm còn 52,8%, thậm chí thấp hơn cả mốc đoán `NO`, trong khi AUC hoàn toàn không đổi.
  >
  > Lý do là ở ngưỡng thấp như 0,32, mô hình gần như báo động 'tái nhập viện' cho hầu hết bệnh nhân, nên F1 chỉ tăng một cách hình thức do lớp 1 vốn chiếm gần một nửa dữ liệu. Điều này nhắc nhở một nguyên tắc rất quan trọng trong y tế: **không chọn ngưỡng mù quáng theo F1**, mà phải cân nhắc trực tiếp chi phí thực tế giữa việc bỏ sót bệnh nhân nguy cơ cao và chi phí quá tải khi cảnh báo nhầm."

### Slide 14: Kiểm chứng nút thắt #2 — Bỏ PCA, chạy Random Forest trên One-Hot *(~1 phút)*

- **Hiển thị trên slide:**
  - So sánh trực tiếp bài toán nhị phân (`y_bin`):

| Dữ liệu | Số cây | `max_depth` | AUC validation | Test Accuracy | Test AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **One-Hot (chưa PCA, 2.396 cột)** | 200 | `None` | **0,6915** | **0,6413** | **0,6957** |
| **PCA 60 chiều** | 400 | 20 | 0,6542 | 0,6085 | 0,6537 |

  - *(Tham chiếu: MLP tốt nhất trên PCA 60 chiều đạt Test Accuracy 0,6212 và Test AUC 0,6683).*
  - Mức tăng: **+0,0420 AUC** và **+3,28 điểm % Accuracy** so với RF-PCA!
- **Lời nói:**
  > "Và đây là thí nghiệm kiểm chứng quan trọng nhất của toàn bộ báo cáo: **nếu bỏ hoàn toàn bước PCA 60 chiều** — vốn chỉ giữ lại 5,55% phương sai — và huấn luyện Random Forest trực tiếp trên ma trận thưa **2.396 cột One-Hot**, chuyện gì sẽ xảy ra?
  >
  > Nhóm thử nghiệm với Random Forest 200 cây, chọn độ sâu trên validation thấy AUC tăng đơn điệu và đạt đỉnh ở `max_depth = None`. Khi đánh giá trên tập test, kết quả nhảy vọt lên **Accuracy 64,13%** và **Test AUC 0,6957**!
  >
  > Con số này không chỉ cao hơn Random Forest trên PCA tới **+0,0420 AUC** và **+3,28 điểm phần trăm Accuracy**, mà còn **vượt xa cả mô hình tốt nhất trên PCA là MLP (0,6683)** dù chỉ dùng 200 cây. Thực nghiệm này khẳng định dứt khoát giả thuyết của nhóm: **nút thắt lớn nhất của pipeline tham khảo chính là việc nén quá mạnh bằng PCA 60 thành phần**, làm thất thoát lượng lớn tín hiệu dự báo từ dữ liệu lâm sàng."

### Slide 15: Khả năng diễn giải — Feature Importance (MDI vs Permutation) *(~1 phút 15 giây)*

- **Hiển thị trên slide:**
  - Hình: `hinh/rf_raw_importance.png` (MDI theo cột One-Hot, MDI gộp theo thuộc tính gốc, và Permutation Importance).
  - Đối chiếu Top đầu của 2 thước đo (gộp theo thuộc tính gốc):
    - **Theo MDI (độ giảm Gini):** #1 `diag_1` (14,11%), #2 `diag_2` (13,69%), #3 `diag_3` (13,67%) → tổng **41,5%**.
    - **Theo Permutation Importance (mức giảm AUC khi xáo trộn nhóm cột trên 3.000 dòng test):**
      - **#1 `number_inpatient`** (số lần nhập viện nội trú năm trước): **−0,0470 AUC**
      - **#2 `discharge_disposition_id`** (hình thức xuất viện): **−0,0250 AUC**
      - **#3 `number_emergency`** (−0,0109) & **#4 `number_outpatient`** (−0,0098)
      - **#5** mới đến `diag_1` (−0,0074).
- **Lời nói:**
  > "Bên cạnh việc tăng mạnh độ chính xác, bỏ PCA còn mang lại lợi thế sống còn trong bài toán y tế là **khả năng diễn giải**. Thay vì 60 tổ hợp tuyến tính khó đọc của PCA, Random Forest trên One-Hot cho phép nhóm đo đóng góp của từng thuộc tính gốc.
  >
  > Ở đây, nhóm đối chiếu hai phương pháp và phát hiện một sự tương phản rất thú vị trên biểu đồ. Nếu chỉ nhìn vào **MDI** — tổng độ giảm độ không thuần khiết Gini — ba mã chẩn đoán `diag_1`, `diag_2`, `diag_3` chiếm tới **41,5%** và đứng top 3 tuyệt đối. Nhưng đây thực chất là một cái bẫy thống kê: **MDI thiên vị rất mạnh các biến có nhiều giá trị khác nhau**, vì mỗi cột chẩn đoán bung ra hơn 700 cột One-Hot nên có quá nhiều cơ hội được chọn để chia nút.
  >
  > Khi chuyển sang **Permutation Importance** — đo trực tiếp mức sụt giảm AUC khi xáo trộn cả nhóm cột gốc trên tập test — bức tranh thật sự mới lộ diện: hai yếu tố quan trọng vượt trội là **`number_inpatient`** (số lần bệnh nhân đã phải nhập viện nội trú trong năm trước, làm giảm tới **0,0470 AUC** khi bị phá bỏ) và **`discharge_disposition_id`** (hình thức xuất viện, giảm **0,0250 AUC**), theo sau là số lần cấp cứu và ngoại trú. Kết quả này khớp hoàn toàn với trực giác lâm sàng: bệnh nhân có tiền sử nhập viện dày đặc và tình trạng xuất viện phức tạp mới là nhóm có nguy cơ tái nhập viện cao nhất."

### Slide 16: Kết luận, Hạn chế & Hướng phát triển *(~1 phút)*

- **Hiển thị trên slide:**
  - **4 kết luận chính:**
    1. Đa lớp: Accuracy dễ đánh lừa; k-NN chưa scale Macro-F1 cao nhất (0,3807), lớp `<30` vẫn là thách thức lớn nhất.
    2. Nhị phân trên PCA: MLP dẫn đầu (AUC 0,6683), vượt Ensemble (0,6644) do trọng số bị pha loãng.
    3. Nút thắt PCA: Bỏ PCA (RF trên One-Hot) đẩy AUC lên **0,6957** (+0,0420).
    4. Yếu tố lâm sàng cốt lõi (Permutation): `number_inpatient` & `discharge_disposition_id`.
  - **Hạn chế & Hướng phát triển:** Mới chạy trên 1 `random_state = 42`; hướng tới huấn luyện trực tiếp trên ma trận thưa / tăng số PC, kết hợp resampling hoặc class-weight với giới hạn độ sâu cho lớp `<30`, chọn ngưỡng theo chi phí y tế, và thử nghiệm các mô hình boosting trên nhiều lần chia dữ liệu.
- **Lời nói:**
  > "Để khép lại phần trình bày, nhóm xin tổng kết 4 thông điệp chính rút ra từ bài tập lớn này:
  >
  > Thứ nhất, ở bài toán **đa lớp** mất cân bằng, Accuracy cao không phản ánh chất lượng phát hiện nhóm nguy cơ `<30`; cần đánh giá bằng Macro-F1 và Recall từng lớp.
  >
  > Thứ hai, trên dữ liệu **60 thành phần PCA**, **MLP** là mô hình mạnh nhất cho bài toán nhị phân với AUC **0,6683**, nhỉnh hơn cả Ensemble do trọng số giữa các mô hình quá sát nhau.
  >
  > Thứ ba, việc **bỏ PCA** để huấn luyện Random Forest trực tiếp trên One-Hot đã đẩy AUC lên **0,6957**, khẳng định rằng nén xuống 60 thành phần (5,55% phương sai) chính là nút thắt lớn nhất.
  >
  > Và thứ tư, nhờ **Permutation Importance**, nhóm chỉ ra được hai yếu tố lâm sàng quan trọng nhất là tiền sử nhập viện nội trú (`number_inpatient`) và hình thức xuất viện (`discharge_disposition_id`), đồng thời tránh được sai lệch của MDI với các mã chẩn đoán bậc cao.
  >
  > Nhóm cũng nhìn nhận thẳng thắn các hạn chế như lớp `<30` vẫn chưa nhận diện hiệu quả và thực nghiệm hiện mới cố định trên một `random_state = 42`. Trong tương lai, hướng phát triển khả thi nhất là bỏ bước PCA cho toàn bộ mô hình, thử nghiệm các dòng mô hình boosting trên ma trận thưa, kết hợp resampling cho lớp `<30` và kiểm định trên nhiều seed.
  >
  > Phần trình bày của Tổ 10 – Nhóm L01 đến đây là kết thúc. Chúng em xin chân thành cảm ơn thầy và các bạn đã lắng nghe, và rất mong nhận được câu hỏi cũng như góp ý từ thầy ạ!"

---

## Phụ lục: Gợi ý trả lời Q&A dự phòng (6 câu hỏi dễ gặp nhất)

1. **Tại sao phải dùng `StratifiedGroupKFold` theo `patient_nbr` mà không dùng `train_test_split` bình thường?** *(Dũng / Chiến trả lời)*
   - Vì bộ dữ liệu có **101.766 lượt nhập viện** nhưng chỉ có **71.518 bệnh nhân** (một bệnh nhân nhập viện nhiều lần). Nếu chia ngẫu nhiên theo dòng, cùng một bệnh nhân sẽ nằm ở cả train và test → mô hình ghi nhớ đặc trưng bệnh nhân đó gây **data leakage**, làm điểm test cao ảo. Nhóm đã kiểm tra bằng `assert` tập giao bệnh nhân giữa train và test bằng rỗng.

2. **Tại sao 60 PC chỉ giữ được 5,55% phương sai, trong khi bài báo CS229 của Wang cũng giảm ~2.500 xuống 60 chiều?** *(Dũng / Sơn trả lời)*
   - Nhóm chạy PCA trên **correlation matrix** (chuẩn hóa từng cột về phương sai 1) để các cột số như `num_lab_procedures` (lên tới >100) không lấn át cột 0/1. Hệ quả là hơn 2.100 cột One-Hot của các mã ICD-9 hiếm (phương sai gốc `p(1 - p)` cực nhỏ) bị khuếch đại lên phương sai 1, làm phương sai dàn đều khắp không gian thay vì tập trung vào vài trục chính. Điều này cũng giải thích vì sao bỏ PCA giúp RF tăng hẳn +0,0420 AUC.

3. **Tại sao Ensemble trọng số AUC lại không vượt qua MLP đơn lẻ?** *(Sơn / Chiến trả lời)*
   - Vì AUC validation của 4 thành viên nằm trong dải hẹp (0,6162 – 0,6706), nên trọng số `w_i ∝ AUC_i` gần như chia đều (0,2395 – 0,2607), làm các mô hình yếu hơn (DT 0,6162, LR 0,6317) pha loãng dự đoán của MLP (0,6706). Ngay cả khi đổi sang `w_i ∝ AUC_i - 0,5` để tăng trọng số MLP lên gần 30%, AUC test chỉ lên 0,6662 và vẫn chưa vượt MLP đơn (0,6683). Muốn Ensemble vượt trội cần các mô hình nền có hiệu năng tương đương hơn hoặc dùng Stacking thay vì weighted average đơn giản.

4. **Tại sao bật `class_weight="balanced"` cho Random Forest mà Recall lớp `<30` vẫn dưới 1%?** *(Chiến trả lời)*
   - Trong thí nghiệm, RF đang chạy cấu hình tốt nhất từ bước tuning là `max_depth = None` (cây mọc tối đa đến khi nút lá thuần khiết). Khi cây đủ sâu để khớp gần hết tập train (train score = 1,0), trọng số lớp tác động rất ít lên nhãn bỏ phiếu cuối cùng. Để cân bằng hiệu quả cần đồng thời giới hạn `max_depth` / tăng `min_samples_leaf`, hoặc kết hợp điều chỉnh ngưỡng xác suất và lấy mẫu lại (oversampling/undersampling).

5. **Tại sao không loại bỏ luôn PCA và chạy lại MLP hay Logistic Regression trên 2.396 cột One-Hot?** *(Chiến / Dũng trả lời)*
   - Mục tiêu ban đầu của nhóm là tái hiện và đối chiếu công bằng với pipeline chuẩn PCA 60 chiều của bài báo tham khảo (Wang CS229) cho toàn bộ các mô hình, sau đó dùng RF trên One-Hot (bước 12) làm thí nghiệm đối chứng để chứng minh nút thắt nằm ở PCA. Với Logistic Regression/Softmax, chạy trực tiếp trên ma trận thưa 2.396 cột hoàn toàn khả thi và là hướng mở rộng đầu tiên nhóm đề xuất ở Chương 4.

6. **Vì sao MDI và Permutation Importance lại khác nhau hoàn toàn? Nên tin cái nào hơn?** *(Chiến trả lời)*
   - Nên tin **Permutation Importance** hơn trong bài toán này. MDI cộng dồn độ giảm Gini trên tập train của tất cả các cột con: 3 thuộc tính `diag_1..3` có hơn 2.174 cột One-Hot nên được chia nút liên tục và bị thổi phồng tầm quan trọng (41,5%). Permutation Importance đánh giá trực tiếp trên tập test bằng cách xáo trộn đồng thời cả nhóm cột thuộc tính gốc và đo mức giảm AUC thực tế, nên không bị thiên vị bởi số lượng giá trị phân loại và phản ánh đúng ý nghĩa lâm sàng (`number_inpatient`, `discharge_disposition_id`).
