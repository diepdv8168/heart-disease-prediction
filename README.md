# BÀI TẬP LỚN MÔN HỌC MÁY (MACHINE LEARNING) - HUCE
**Mã học phần:** 608807 | **Khoa:** Công nghệ Thông tin – Trường Đại học Xây dựng Hà Nội  
**Đề tài 11:** Dự báo Nguy cơ Mắc Bệnh Tim Mạch (*Cardiovascular Disease Risk Prediction*) – **Nhóm 8**

---

## Cấu Trúc Mã Nguồn (Repository Structure)

```text
03_SourceCode/
├── data/
│   ├── cardio_train.csv              # Dữ liệu gốc (70,000 bản ghi)
│   └── cardio_cleaned.csv            # Dữ liệu sau làm sạch & Feature Engineering (68,599 bản ghi)
├── notebooks/
│   ├── 01_EDA_Preprocessing.ipynb    # Bước 1: EDA, làm sạch ngoại lai y khoa, Feature Engineering & Pipeline
│   └── 02_Modeling_Evaluation.ipynb  # Bước 2: So sánh 7 mô hình, RandomizedSearchCV, Curve, Test & Xuất model
├── models/
│   └── best_model.joblib             # Pipeline tối ưu (HistGradientBoosting Tuned)
├── reports/
│   └── results_all_models.csv        # Bảng so sánh 7 mô hình (5-Fold Stratified CV)
├── predict.py                        # Script dự đoán mẫu bệnh nhân mới (CLI & module)
├── app.py                            # Giao diện Web Demo tương tác (Streamlit)
├── requirements.txt                  # Danh sách thư viện cần thiết
└── README.md                         # Hướng dẫn cài đặt và sử dụng
```

---

## Hướng Dẫn Cài Đặt & Chạy Thử

1. **Yêu cầu môi trường:** Python `>= 3.10`
2. **Cài đặt thư viện:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Chạy dự đoán nhanh qua dòng lệnh (`predict.py`):**
   ```bash
   # Chạy với 2 hồ sơ bệnh nhân mẫu (nguy cơ thấp & nguy cơ cao)
   python predict.py

   # Hoặc nhập trực tiếp thông số bệnh nhân mới
   python predict.py --age 55 --gender 2 --height 170 --weight 78 --ap_hi 145 --ap_lo 90 --cholesterol 2 --gluc 1 --smoke 0 --alco 0 --active 1
   ```
4. **Chạy Web App Demo (`app.py`):**
   ```bash
   streamlit run app.py
   ```

---

## Tóm Tắt Kết Quả Thực Nghiệm (Zero Data Leakage)

### 1. Bước 1 – EDA & Tiền xử lý (`01_EDA_Preprocessing.ipynb`)
- Làm sạch 1,401 bản ghi ngoại lai phi sinh lý (huyết áp âm, huyết áp nghịch đảo, chiều cao/cân nặng bất thường), giữ lại **68,599 bản ghi sạch** (`Train: 54,879` / `Test: 13,720`, chia `80/20` phân tầng `random_state=42`).
- Kỹ nghệ đặc trưng bổ sung: `age_years`, `bmi`, `bmi_category` (WHO), `pulse_pressure`, `map`, `bp_category` (AHA 2017), `risk_score`, `age_group`.

### 2. Bước 2 – So sánh 7 Mô hình (5-Fold Stratified CV trên Train)
| Mô hình | CV Accuracy | CV Precision | CV Recall | CV F1 | CV ROC-AUC | Gap (Train − CV) |
|---|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting** | 0.7344 | 0.7548 | 0.6860 | 0.7187 | **0.8012** | 0.0106 |
| **HistGradientBoosting** | 0.7344 | 0.7553 | 0.6852 | 0.7185 | **0.8007** | 0.0136 |
| Random Forest (depth=12) | 0.7332 | 0.7531 | 0.6856 | 0.7177 | 0.7991 | 0.0611 |
| Logistic Regression | 0.7297 | 0.7632 | 0.6578 | 0.7065 | 0.7944 | 0.0006 |
| Decision Tree (depth=5) | 0.7305 | 0.7569 | 0.6709 | 0.7111 | 0.7905 | 0.0034 |
| k-NN (k=5) | 0.6964 | 0.6965 | 0.6846 | 0.6905 | 0.7442 | 0.1259 |
| Dummy (most_frequent) | 0.5053 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0000 |

### 3. Bước 3 & 4 – Tinh chỉnh & Đánh giá trên Test Set độc lập
- **Mô hình tối ưu sau `RandomizedSearchCV`:** `HistGradientBoosting (Tuned)` (`CV ROC-AUC = 0.8012`).
- **Kết quả trên Test Set độc lập (13,720 mẫu):**
  - Ngưỡng mặc định `0.50`: **ROC-AUC = `0.8021`**, Accuracy = `0.7343`, Precision = `0.7515`, Recall = `0.6915`, F1 = `0.7202` (khớp sát CV → xác nhận **không có Data Leakage**).
  - Ngưỡng sàng lọc `0.40`: **Recall tăng lên `0.7822`**, **F1 tăng lên `0.7377`**, giảm số ca bỏ sót bệnh (`False Negatives`) từ `2,094` xuống `1,478`.
- Mô hình Pipeline hoàn chỉnh đã được xuất ra `models/best_model.joblib`.
