import re
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import clone

RATE = 19650  # Kurs asumsi tetap dari notebook, bukan kurs berjalan.
DATA_FILE = "dataset.csv"

REQUIRED_COLUMNS = [
    "Company", "Product", "TypeName", "Inches", "ScreenResolution",
    "CPU_Company", "CPU_Type", "CPU_Frequency (GHz)", "RAM (GB)",
    "Memory", "GPU_Company", "GPU_Type", "OpSys", "Weight (kg)",
    "Price (Euro)"
]

st.set_page_config(
    page_title="Prediksi Harga Laptop",
    page_icon="💻",
    layout="wide"
)

def cpu_series(s):
    s = str(s).lower()
    for key, label in [
        ("core i7", "Core i7"), ("core i5", "Core i5"),
        ("core i3", "Core i3"), ("core m", "Core M"),
        ("celeron", "Celeron"), ("pentium", "Pentium"), ("atom", "Atom")
    ]:
        if key in s:
            return label
    if re.search(r"\ba[0-9]", s):
        return "A-Series"
    return "Other"


def gpu_family(s):
    s = str(s).lower()
    if "quadro" in s:
        return "Quadro"
    if "gtx" in s:
        return "GeForce GTX"
    if "geforce" in s and " mx" in s:
        return "GeForce MX"
    if "geforce" in s:
        return "GeForce Other"
    if "intel" in s:
        return "Intel Graphics"
    if "radeon" in s:
        return "Radeon"
    return "Other"


def make_features(frame):
    f = pd.DataFrame(index=frame.index)

    def col(name):
        return frame[name].fillna("").astype(str)

    for dest, src in [
        ("company", "Company"), ("type_name", "TypeName"),
        ("cpu_company", "CPU_Company"), ("gpu_company", "GPU_Company"),
        ("os", "OpSys")
    ]:
        f[dest] = col(src).str.strip().replace("", np.nan)

    f["os"] = f["os"].replace({"Mac OS X": "macOS"})
    f["cpu_series"] = col("CPU_Type").map(cpu_series)
    f["gpu_family"] = col("GPU_Type").map(gpu_family)

    for dest, src in [
        ("cpu_freq_ghz", "CPU_Frequency (GHz)"),
        ("ram_gb", "RAM (GB)"),
        ("weight_kg", "Weight (kg)")
    ]:
        f[dest] = pd.to_numeric(frame[src], errors="coerce")

    mem = col("Memory")

    def capacity(s):
        parts = re.findall(r"(\d+(?:\.\d+)?)\s*(GB|TB)", s, flags=re.I)
        return sum(
            float(v) * (1024 if u.upper() == "TB" else 1)
            for v, u in parts
        ) if parts else np.nan

    f["storage_gb"] = mem.map(capacity)
    f["n_drives"] = mem.map(
        lambda s: len(re.findall(r"\d+(?:\.\d+)?\s*(?:GB|TB)", s, flags=re.I))
    )

    for name in ["ssd", "hdd", "flash"]:
        f["has_" + name] = mem.str.contains(name, case=False).astype(int)

    screen = col("ScreenResolution")
    f["touchscreen"] = screen.str.contains("touch", case=False).astype(int)
    f["ips_panel"] = screen.str.contains("ips", case=False).astype(int)
    f["res_width"] = screen.map(
        lambda s: float(m.group(1))
        if (m := re.search(r"(\d{3,5})x(\d{3,5})", s)) else np.nan
    )

    def ppi(row):
        raw = row["ScreenResolution"] if pd.notna(row["ScreenResolution"]) else ""
        m = re.search(r"(\d{3,5})x(\d{3,5})", raw)
        inch = pd.to_numeric(row["Inches"], errors="coerce")
        if m and pd.notna(inch) and inch > 0:
            return np.hypot(float(m[1]), float(m[2])) / inch
        return np.nan

    f["ppi"] = frame.apply(ppi, axis=1)
    return f


@st.cache_data(show_spinner=False)
def load_dataset():
    data = pd.read_csv(DATA_FILE)
    missing = set(REQUIRED_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(
            "Kolom dataset tidak ditemukan: " + ", ".join(sorted(missing))
        )
    data = data.drop_duplicates().copy()
    data["Price (Euro)"] = pd.to_numeric(
        data["Price (Euro)"], errors="coerce"
    )
    data = data.loc[data["Price (Euro)"].gt(0)].reset_index(drop=True)
    if len(data) < 10:
        raise ValueError("Dataset terlalu sedikit untuk proses pelatihan model.")
    return data


@st.cache_resource(show_spinner="Melatih dan mengevaluasi model. Mohon tunggu...")
def train_models(data):
    X = make_features(data)
    y = data["Price (Euro)"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    num = [
        "cpu_freq_ghz", "ram_gb", "weight_kg", "storage_gb",
        "res_width", "ppi", "n_drives"
    ]
    bin_cols = [
        "has_ssd", "has_hdd", "has_flash", "touchscreen", "ips_panel"
    ]
    cat = [
        "company", "type_name", "cpu_company", "cpu_series",
        "gpu_company", "gpu_family", "os"
    ]

    pre = ColumnTransformer([
        (
            "num",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler())
            ]),
            num
        ),
        ("bin", "passthrough", bin_cols),
        (
            "cat",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore"))
            ]),
            cat
        )
    ])

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_features="sqrt",
            random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=4,
            subsample=0.7, random_state=42
        )
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    fitted = {}
    rows = []

    for name, estimator in models.items():
        model = TransformedTargetRegressor(
            regressor=Pipeline([
                ("prep", clone(pre)),
                ("model", estimator)
            ]),
            func=np.log1p,
            inverse_func=np.expm1
        )
        scores = -cross_val_score(
            model, X_train, y_train, cv=cv,
            scoring="neg_root_mean_squared_error", n_jobs=1
        )
        model.fit(X_train, y_train)
        pred = np.maximum(0, model.predict(X_test))
        fitted[name] = model
        rows.append({
            "Model": name,
            "CV RMSE (EUR)": scores.mean(),
            "MAE (EUR)": mean_absolute_error(y_test, pred),
            "RMSE (EUR)": np.sqrt(mean_squared_error(y_test, pred)),
            "R²": r2_score(y_test, pred),
            "MAPE (%)": np.mean(
                np.abs((y_test.to_numpy() - pred) / y_test.to_numpy())
            ) * 100
        })

    results = pd.DataFrame(rows).set_index("Model")
    best_name = results["CV RMSE (EUR)"].idxmin()
    return fitted[best_name], best_name, results, len(X_train), len(X_test)


st.title("💻 Laptop Price Predictor")
st.subheader("Sistem Prediksi Harga Laptop Menggunakan Machine Learning")
st.caption(
    "Prediksi menggunakan spesifikasi laptop. Kurs konversi yang digunakan "
    "adalah asumsi tetap Rp19.650 per EUR, bukan kurs berjalan."
)

try:
    data = load_dataset()
except FileNotFoundError:
    st.error(
        "File dataset.csv belum ditemukan. Unggah dataset CSV asli ke "
        "repository GitHub dan letakkan sejajar dengan app.py."
    )
    st.info(
        "Dataset harus memiliki 15 kolom sesuai notebook: Company, Product, "
        "TypeName, Inches, ScreenResolution, CPU_Company, CPU_Type, "
        "CPU_Frequency (GHz), RAM (GB), Memory, GPU_Company, GPU_Type, "
        "OpSys, Weight (kg), dan Price (Euro)."
    )
    st.stop()
except Exception as exc:
    st.error(f"Gagal membaca dataset: {exc}")
    st.stop()

try:
    best_model, best_name, results, train_count, test_count = train_models(data)
except Exception as exc:
    st.error(f"Gagal melatih model: {exc}")
    st.stop()

st.success(f"Model terbaik berdasarkan CV RMSE: {best_name}")
m1, m2, m3 = st.columns(3)
m1.metric("Jumlah data", f"{len(data):,}")
m2.metric("Data pelatihan", f"{train_count:,}")
m3.metric("Data pengujian", f"{test_count:,}")

with st.expander("Lihat hasil evaluasi ketiga algoritma"):
    st.dataframe(results.round(3), use_container_width=True)
    st.caption(
        "Model dipilih berdasarkan nilai CV RMSE terendah pada data latih. "
        "Metrik pengujian ditampilkan sebagai evaluasi."
    )

st.divider()
st.header("Masukkan Spesifikasi Laptop")
st.write("Lengkapi spesifikasi berikut, kemudian tekan tombol Prediksi.")

def choices(column):
    values = sorted(data[column].dropna().astype(str).unique().tolist())
    return values if values else ["Tidak diketahui"]

with st.form("prediction_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("#### Identitas Laptop")
        company = st.selectbox("Merek", choices("Company"))
        type_name = st.selectbox("Tipe laptop", choices("TypeName"))
        operating_system = st.selectbox("Sistem operasi", choices("OpSys"))
        inches = st.number_input(
            "Ukuran layar (inci)", min_value=5.0, max_value=25.0,
            value=15.6, step=0.1
        )

    with c2:
        st.markdown("#### Prosesor dan Memori")
        cpu_company = st.selectbox("Produsen CPU", choices("CPU_Company"))
        cpu_type = st.selectbox("Jenis prosesor", choices("CPU_Type"))
        cpu_frequency = st.number_input(
            "Frekuensi CPU (GHz)", min_value=0.1, max_value=10.0,
            value=2.5, step=0.1
        )
        ram = st.number_input(
            "RAM (GB)", min_value=1.0, max_value=128.0,
            value=8.0, step=1.0
        )
        weight = st.number_input(
            "Berat laptop (kg)", min_value=0.1, max_value=10.0,
            value=2.0, step=0.1
        )

    with c3:
        st.markdown("#### Penyimpanan dan Grafis")
        memory = st.selectbox("Penyimpanan", choices("Memory"))
        screen_resolution = st.selectbox(
            "Resolusi layar", choices("ScreenResolution")
        )
        gpu_company = st.selectbox("Produsen GPU", choices("GPU_Company"))
        gpu_type = st.selectbox("Jenis GPU", choices("GPU_Type"))

    submitted = st.form_submit_button(
        "🔎 Prediksi Harga Laptop", type="primary", use_container_width=True
    )

if submitted:
    input_row = {
        "Company": company,
        "Product": "Input",
        "TypeName": type_name,
        "Inches": inches,
        "ScreenResolution": screen_resolution,
        "CPU_Company": cpu_company,
        "CPU_Type": cpu_type,
        "CPU_Frequency (GHz)": cpu_frequency,
        "RAM (GB)": ram,
        "Memory": memory,
        "GPU_Company": gpu_company,
        "GPU_Type": gpu_type,
        "OpSys": operating_system,
        "Weight (kg)": weight
    }
    input_features = make_features(pd.DataFrame([input_row]))
    predicted_eur = max(0.0, float(best_model.predict(input_features)[0]))
    predicted_idr = predicted_eur * RATE

    st.divider()
    st.subheader("Hasil Prediksi")
    st.metric("Estimasi Harga Laptop", f"Rp {predicted_idr:,.0f}".replace(",", "."))
    st.write(f"**Model yang digunakan:** {best_name}")
    st.write(f"**Estimasi harga dalam EUR:** €{predicted_eur:,.2f}")
    st.caption(
        f"Perhitungan menggunakan kurs asumsi Rp{RATE:,.0f} per EUR. "
        "Hasil merupakan estimasi model, bukan harga jual resmi."
    )

st.divider()
st.caption("Proyek Data Mining — Prediksi Harga Laptop")
