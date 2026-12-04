"""
Web App Demo dự báo nguy cơ bệnh tim mạch bằng Streamlit.
Nhóm 8 – Đề tài 11: Dự báo Nguy cơ Mắc Bệnh Tim Mạch (HUCE).

Chạy ứng dụng:
    streamlit run app.py
"""

import streamlit as st
from predict import DEFAULT_THRESHOLD, load_model, predict_patient

st.set_page_config(
    page_title="Dự báo Nguy cơ Bệnh Tim Mạch – Nhóm 8",
    page_icon=None,
    layout="centered",
)

st.title("Hệ thống Sàng lọc & Dự báo Nguy cơ Bệnh Tim Mạch")
st.caption("Bài tập lớn Học máy (608807 – HUCE) | Nhóm 8 | Mô hình ML Pipeline + AHA 2017")


@st.cache_resource
def get_model():
    return load_model()


try:
    model = get_model()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

with st.form("patient_form"):
    st.subheader("1. Thông tin nhân khẩu học & Thể chất")
    col1, col2 = st.columns(2)
    with col1:
        age_years = st.number_input("Tuổi (năm)", min_value=20.0, max_value=90.0, value=52.0, step=1.0)
        height = st.number_input("Chiều cao (cm)", min_value=120.0, max_value=220.0, value=168.0, step=1.0)
    with col2:
        gender_label = st.selectbox("Giới tính", ["Nữ (1)", "Nam (2)"])
        gender = 1 if "Nữ" in gender_label else 2
        weight = st.number_input("Cân nặng (kg)", min_value=35.0, max_value=200.0, value=70.0, step=0.5)

    st.subheader("2. Chỉ số Huyết áp & Sinh hóa")
    col3, col4 = st.columns(2)
    with col3:
        ap_hi = st.number_input("Huyết áp tâm thu – ap_hi (mmHg)", min_value=70, max_value=240, value=125, step=1)
        cholesterol = st.selectbox(
            "Cholesterol",
            options=[1, 2, 3],
            format_func=lambda x: {1: "1 – Bình thường", 2: "2 – Trên chuẩn", 3: "3 – Rất cao"}[x],
        )
    with col4:
        ap_lo = st.number_input("Huyết áp tâm trương – ap_lo (mmHg)", min_value=40, max_value=180, value=80, step=1)
        gluc = st.selectbox(
            "Đường huyết (Glucose)",
            options=[1, 2, 3],
            format_func=lambda x: {1: "1 – Bình thường", 2: "2 – Trên chuẩn", 3: "3 – Rất cao"}[x],
        )

    st.subheader("3. Lối sống & Ngưỡng sàng lọc")
    col5, col6, col7 = st.columns(3)
    with col5:
        smoke = int(st.checkbox("Hút thuốc lá"))
    with col6:
        alco = int(st.checkbox("Uống rượu bia"))
    with col7:
        active = int(st.checkbox("Vận động thể lực đều đặn", value=True))

    threshold = st.slider(
        "Ngưỡng quyết định (Threshold – mặc định 0.40 để tăng Recall, giảm bỏ sót bệnh)",
        min_value=0.25,
        max_value=0.70,
        value=float(DEFAULT_THRESHOLD),
        step=0.05,
    )

    submitted = st.form_submit_button("Dự báo nguy cơ", use_container_width=True)

if submitted:
    if ap_hi <= ap_lo:
        st.error("Huyết áp tâm thu (ap_hi) phải lớn hơn huyết áp tâm trương (ap_lo).")
    else:
        patient = {
            "age_years": age_years,
            "gender": gender,
            "height": height,
            "weight": weight,
            "ap_hi": ap_hi,
            "ap_lo": ap_lo,
            "cholesterol": cholesterol,
            "gluc": gluc,
            "smoke": smoke,
            "alco": alco,
            "active": active,
        }
        result = predict_patient(patient, model=model, threshold=threshold)
        info = result["derived_features"]

        st.divider()
        st.subheader("Kết quả đánh giá")

        m1, m2, m3 = st.columns(3)
        m1.metric("Xác suất nguy cơ", f"{result['probability_pct']:.1f}%")
        m2.metric("Phân độ HA (AHA 2017)", info["bp_category"])
        m3.metric("BMI (WHO)", f"{info['bmi']} ({info['bmi_category']})")

        if result["prediction"] == 1:
            st.error(
                f"**NGUY CƠ CAO ({result['risk_level']})** – Xác suất ước tính **{result['probability_pct']:.2f}%** "
                f"(vượt ngưỡng sàng lọc {threshold:.2f}). Khuyến nghị khám chuyên khoa tim mạch sớm."
            )
        else:
            st.success(
                f"**NGUY CƠ THẤP** – Xác suất ước tính **{result['probability_pct']:.2f}%** "
                f"(dưới ngưỡng sàng lọc {threshold:.2f}). Tiếp tục duy trì lối sống lành mạnh và theo dõi định kỳ."
            )

        with st.expander("Chi tiết các chỉ số kỹ nghệ đặc trưng (Feature Engineering)"):
            st.write(
                {
                    "Pulse Pressure (mmHg)": info["pulse_pressure"],
                    "MAP – Huyết áp động mạch trung bình (mmHg)": info["map"],
                    "Thang điểm rủi ro lối sống (0–6)": info["risk_score"],
                    "Nhóm tuổi": info["age_group"],
                }
            )
