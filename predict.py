"""
Script dự đoán nguy cơ mắc bệnh tim mạch (Deployment Prototype).
Nhóm 8 – Đề tài 11: Dự báo Nguy cơ Mắc Bệnh Tim Mạch (HUCE).

Cách dùng (CLI):
    python predict.py --age 55 --gender 2 --height 170 --weight 78 --ap_hi 145 --ap_lo 90 --cholesterol 2 --gluc 1 --smoke 0 --alco 0 --active 1
    python predict.py   # Chạy thử với 2 hồ sơ bệnh nhân mẫu (nguy cơ thấp & nguy cơ cao)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_model.joblib"
DEFAULT_THRESHOLD = 0.40  # Ngưỡng ưu tiên Recall (giảm bỏ sót bệnh nhân tim mạch)


def categorize_bmi(bmi: float) -> str:
    """Phân nhóm BMI theo chuẩn WHO (khớp 01_EDA_Preprocessing.ipynb)."""
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25.0:
        return "Normal"
    if bmi < 30.0:
        return "Overweight"
    return "Obese"


def categorize_bp(ap_hi: float, ap_lo: float) -> str:
    """Phân độ tăng huyết áp theo AHA 2017 (khớp 01_EDA_Preprocessing.ipynb)."""
    if ap_hi > 180 or ap_lo > 120:
        return "Crisis"
    if ap_hi >= 140 or ap_lo >= 90:
        return "Stage 2 HTN"
    if (130 <= ap_hi <= 139) or (80 <= ap_lo <= 89):
        return "Stage 1 HTN"
    if (120 <= ap_hi <= 129) and (ap_lo < 80):
        return "Elevated"
    return "Normal"


def categorize_age_group(age_years: float) -> str:
    """Phân nhóm tuổi theo bins=[29, 39, 49, 54, 59, 70] (khớp 01_EDA_Preprocessing.ipynb)."""
    if age_years <= 39:
        return "<40"
    if age_years <= 49:
        return "40-49"
    if age_years <= 54:
        return "50-54"
    if age_years <= 59:
        return "55-59"
    return "60+"


def build_feature_dataframe(patient: dict[str, Any]) -> pd.DataFrame:
    """
    Chuyển đổi thông số thô của bệnh nhân thành DataFrame đủ 18 đặc trưng
    giống hệt ma trận X trong 01_EDA_Preprocessing.ipynb & 02_Modeling_Evaluation.ipynb.
    """
    age_years = round(float(patient["age_years"]), 1)
    gender = int(patient["gender"])          # 1: Nữ, 2: Nam
    height = float(patient["height"])        # cm
    weight = float(patient["weight"])        # kg
    ap_hi = float(patient["ap_hi"])          # mmHg (tâm thu)
    ap_lo = float(patient["ap_lo"])          # mmHg (tâm trương)
    cholesterol = int(patient["cholesterol"])  # 1, 2, 3
    gluc = int(patient["gluc"])                # 1, 2, 3
    smoke = int(patient["smoke"])              # 0, 1
    alco = int(patient["alco"])                # 0, 1
    active = int(patient["active"])            # 0, 1

    bmi = round(weight / ((height / 100.0) ** 2), 2)
    bmi_category = categorize_bmi(bmi)
    pulse_pressure = ap_hi - ap_lo
    map_val = round(ap_lo + (ap_hi - ap_lo) / 3.0, 2)
    bp_category = categorize_bp(ap_hi, ap_lo)
    risk_score = (
        smoke
        + alco
        + (1 - active)
        + int(cholesterol > 1)
        + int(gluc > 1)
        + int(bmi >= 30.0)
    )
    age_group = categorize_age_group(age_years)

    row = {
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
        "age_years": age_years,
        "bmi": bmi,
        "bmi_category": bmi_category,
        "pulse_pressure": pulse_pressure,
        "map": map_val,
        "bp_category": bp_category,
        "risk_score": risk_score,
        "age_group": age_group,
    }
    return pd.DataFrame([row])


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH):
    """Nạp Pipeline tối ưu đã xuất từ Notebook 02."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy mô hình tại '{path}'. Hãy chạy notebooks/02_Modeling_Evaluation.ipynb trước."
        )
    return joblib.load(path)


def predict_patient(
    patient: dict[str, Any],
    model=None,
    threshold: float = DEFAULT_THRESHOLD,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Dự đoán xác suất và phân loại nguy cơ bệnh tim mạch cho 1 bệnh nhân."""
    if model is None:
        model = load_model(model_path)

    features_df = build_feature_dataframe(patient)
    prob = float(model.predict_proba(features_df)[0, 1])
    pred_label = int(prob >= threshold)

    if prob >= 0.70:
        risk_level = "Rất cao"
    elif prob >= threshold:
        risk_level = "Cao (Cần khám sàng lọc)"
    else:
        risk_level = "Thấp"

    return {
        "probability": round(prob, 4),
        "probability_pct": round(prob * 100, 2),
        "prediction": pred_label,
        "risk_level": risk_level,
        "threshold": threshold,
        "derived_features": {
            "bmi": float(features_df.loc[0, "bmi"]),
            "bmi_category": str(features_df.loc[0, "bmi_category"]),
            "pulse_pressure": float(features_df.loc[0, "pulse_pressure"]),
            "map": float(features_df.loc[0, "map"]),
            "bp_category": str(features_df.loc[0, "bp_category"]),
            "risk_score": int(features_df.loc[0, "risk_score"]),
            "age_group": str(features_df.loc[0, "age_group"]),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dự báo nguy cơ mắc bệnh tim mạch từ chỉ số lâm sàng.")
    parser.add_argument("--age", type=float, help="Tuổi (năm), ví dụ: 55")
    parser.add_argument("--gender", type=int, choices=[1, 2], help="Giới tính (1: Nữ, 2: Nam)")
    parser.add_argument("--height", type=float, help="Chiều cao (cm), ví dụ: 170")
    parser.add_argument("--weight", type=float, help="Cân nặng (kg), ví dụ: 72")
    parser.add_argument("--ap_hi", type=float, help="Huyết áp tâm thu (mmHg), ví dụ: 130")
    parser.add_argument("--ap_lo", type=float, help="Huyết áp tâm trương (mmHg), ví dụ: 85")
    parser.add_argument("--cholesterol", type=int, choices=[1, 2, 3], help="Cholesterol (1: BT, 2: Cao, 3: Rất cao)")
    parser.add_argument("--gluc", type=int, choices=[1, 2, 3], help="Đường huyết (1: BT, 2: Cao, 3: Rất cao)")
    parser.add_argument("--smoke", type=int, choices=[0, 1], default=0, help="Hút thuốc (0/1)")
    parser.add_argument("--alco", type=int, choices=[0, 1], default=0, help="Uống rượu bia (0/1)")
    parser.add_argument("--active", type=int, choices=[0, 1], default=1, help="Vận động thể lực (0/1)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Ngưỡng quyết định (mặc định 0.40)")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH), help="Đường dẫn file .joblib")
    return parser.parse_args()


def _print_result(title: str, result: dict[str, Any]) -> None:
    df_info = result["derived_features"]
    print(f"\n=== {title} ===")
    print(f"  Xác suất mắc bệnh : {result['probability_pct']:.2f}% (ngưỡng = {result['threshold']})")
    print(f"  Kết luận dự đoán  : {'CÓ NGUY CƠ (1)' if result['prediction'] == 1 else 'NGUY CƠ THẤP (0)'} – Mức: {result['risk_level']}")
    print(
        f"  Chỉ số lâm sàng   : BMI={df_info['bmi']} ({df_info['bmi_category']}) | "
        f"BP={df_info['bp_category']} | MAP={df_info['map']} | "
        f"PulsePressure={df_info['pulse_pressure']} | RiskScore={df_info['risk_score']}/6"
    )


if __name__ == "__main__":
    args = parse_args()
    model = load_model(args.model)

    if args.age is not None:
        patient_input = {
            "age_years": args.age,
            "gender": args.gender or 2,
            "height": args.height or 170.0,
            "weight": args.weight or 70.0,
            "ap_hi": args.ap_hi or 120.0,
            "ap_lo": args.ap_lo or 80.0,
            "cholesterol": args.cholesterol or 1,
            "gluc": args.gluc or 1,
            "smoke": args.smoke,
            "alco": args.alco,
            "active": args.active,
        }
        _print_result("KẾT QUẢ DỰ ĐOÁN BỆNH NHÂN", predict_patient(patient_input, model=model, threshold=args.threshold))
    else:
        demo_patients = [
            (
                "Bệnh nhân mẫu 1 (Khỏe mạnh, 38 tuổi)",
                {
                    "age_years": 38, "gender": 1, "height": 162, "weight": 55,
                    "ap_hi": 115, "ap_lo": 75, "cholesterol": 1, "gluc": 1,
                    "smoke": 0, "alco": 0, "active": 1,
                },
            ),
            (
                "Bệnh nhân mẫu 2 (Nguy cơ cao, 60 tuổi, Tăng HA độ 2)",
                {
                    "age_years": 60, "gender": 2, "height": 168, "weight": 88,
                    "ap_hi": 160, "ap_lo": 100, "cholesterol": 3, "gluc": 2,
                    "smoke": 1, "alco": 1, "active": 0,
                },
            ),
        ]
        for label, sample in demo_patients:
            _print_result(label, predict_patient(sample, model=model, threshold=args.threshold))
