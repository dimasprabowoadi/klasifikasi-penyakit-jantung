from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

st.set_page_config(page_title="Klasifikasi Penyakit Jantung (KNN)", layout="wide")

NUM_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CAT_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
OUTLIER_COLS = ["trestbps", "chol", "thalach", "oldpeak"]
NOM_COLS = ["cp", "restecg", "slope", "thal"]
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
LABELS = [0, 1, 2, 3, 4]


# ---------- Preprocessing (urutan sama dengan notebook) ----------
def transform(X, prep):
    X = X.copy()
    X[NUM_COLS] = prep["num_imp"].transform(X[NUM_COLS])
    X[CAT_COLS] = prep["cat_imp"].transform(X[CAT_COLS])
    for col, (lower, upper) in prep["bounds"].items():
        X[col] = X[col].clip(lower=lower, upper=upper)
    nom = pd.DataFrame(prep["ohe"].transform(X[NOM_COLS]),
                       columns=prep["ohe"].get_feature_names_out(NOM_COLS),
                       index=X.index)
    X = pd.concat([X.drop(columns=NOM_COLS), nom], axis=1)
    X[NUM_COLS] = prep["scaler"].transform(X[NUM_COLS])
    return X


def fit_preprocessing(X_train):
    X = X_train.copy()
    num_imp = SimpleImputer(strategy="median")
    X[NUM_COLS] = num_imp.fit_transform(X[NUM_COLS])
    cat_imp = SimpleImputer(strategy="most_frequent")
    X[CAT_COLS] = cat_imp.fit_transform(X[CAT_COLS])

    bounds = {}
    for col in OUTLIER_COLS:
        q1, q3 = X[col].quantile(0.25), X[col].quantile(0.75)
        iqr = q3 - q1
        bounds[col] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        X[col] = X[col].clip(*bounds[col])

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    nom = pd.DataFrame(ohe.fit_transform(X[NOM_COLS]),
                       columns=ohe.get_feature_names_out(NOM_COLS), index=X.index)
    X = pd.concat([X.drop(columns=NOM_COLS), nom], axis=1)
    scaler = MinMaxScaler().fit(X[NUM_COLS])
    return {"num_imp": num_imp, "cat_imp": cat_imp, "bounds": bounds,
            "ohe": ohe, "scaler": scaler}


# ---------- Weighted KNN ----------
def hitung_bobot(x, y):
    kelas_unik = np.unique(y)
    porsi_miss = 1 / (len(kelas_unik) - 1)
    total_hit = np.zeros(x.shape[1])
    total_miss = np.zeros(x.shape[1])
    for i in range(len(x)):
        jarak = np.abs(x - x[i]).sum(axis=1)
        jarak[i] = np.inf
        for kelas in kelas_unik:
            kandidat = np.where(y == kelas, jarak, np.inf)
            j = np.argmin(kandidat)
            if np.isinf(kandidat[j]):
                continue
            selisih = np.abs(x[i] - x[j])
            if kelas == y[i]:
                total_hit += selisih
            else:
                total_miss += porsi_miss * selisih
    return np.clip(total_miss - total_hit, 0, None)


def prediksi_weighted(x_tr, y_tr, x_te, bobot, k=5):
    hasil = []
    for u in x_te:
        jarak = np.sum(bobot * np.abs(x_tr - u), axis=1)
        idx = np.argsort(jarak)[:k]
        jarak_k, kelas_k = jarak[idx], y_tr[idx]
        if len(np.unique(kelas_k)) == k:
            hasil.append(kelas_k[np.argmin(jarak_k)])
        else:
            kelas = np.unique(kelas_k)
            suara = [np.sum(1 / (jarak_k[kelas_k == c] + 1e-9)) for c in kelas]
            hasil.append(kelas[np.argmax(suara)])
    return np.array(hasil)


# ---------- Latih semua model ----------
@st.cache_resource(show_spinner="Melatih model...")
def latih(df):
    df = df.drop_duplicates().copy()
    for c in ["ca", "thal", "chol"]:
        df[f"{c}_missing"] = df[c].isna().astype(int)
    X = df.drop(columns=["num", "city"], errors="ignore")
    y = df["num"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    prep = fit_preprocessing(X_train)
    Xtr, Xte = transform(X_train, prep), transform(X_test, prep)
    x_tr, x_te = Xtr.to_numpy(float), Xte.to_numpy(float)
    y_tr = y_train.to_numpy()

    grid = GridSearchCV(KNeighborsClassifier(algorithm="brute", metric="euclidean"),
                        {"n_neighbors": list(range(1, 26, 2))}, cv=5, scoring="accuracy")
    grid.fit(x_tr, y_tr)
    best_k = grid.best_params_["n_neighbors"]

    biasa = KNeighborsClassifier(n_neighbors=6, algorithm="brute",
                                 metric="manhattan").fit(x_tr, y_tr)
    kd = KNeighborsClassifier(n_neighbors=best_k, algorithm="kd_tree",
                              metric="euclidean").fit(x_tr, y_tr)
    bobot = hitung_bobot(x_tr, y_tr)

    models = {
        "Weighted KNN (k=5)": lambda x: prediksi_weighted(x_tr, y_tr, x, bobot),
        "KNN Biasa (k=6, Manhattan)": biasa.predict,
        f"KNN K-d Tree (k={best_k}, Euclidean)": kd.predict,
    }
    cv = pd.DataFrame({"k": list(range(1, 26, 2)),
                       "Akurasi CV": grid.cv_results_["mean_test_score"]})
    return {"prep": prep, "models": models, "x_te": x_te, "y_test": y_test.to_numpy(),
            "cv": cv, "bobot": pd.Series(bobot, index=Xtr.columns)}


# ---------- Data ----------
st.title("Klasifikasi Penyakit Jantung dengan KNN")

folder = Path(__file__).parent
lokal = [folder / n for n in ("data_oke.csv", "data_oke (1).csv") if (folder / n).exists()]
upload = st.sidebar.file_uploader("Upload dataset (CSV)", type="csv")
sumber = upload or (lokal[0] if lokal else None)
if sumber is None:
    st.info("Upload file data_oke.csv di sidebar untuk memulai.")
    st.stop()

df = pd.read_csv(sumber)
kurang = [c for c in FEATURES + ["num"] if c not in df.columns]
if kurang:
    st.error(f"Kolom berikut tidak ada di CSV: {', '.join(kurang)}")
    st.stop()

hasil = latih(df)
nama_model = st.sidebar.selectbox("Model", list(hasil["models"]))
model = hasil["models"][nama_model]

tab_pred, tab_eval, tab_data = st.tabs(["Prediksi", "Evaluasi", "Data"])

# ---------- Prediksi ----------
with tab_pred:
    def pilih(label, opsi, kolom):
        return kolom.selectbox(label, list(opsi), format_func=opsi.get)

    YA_TIDAK = {0: "Tidak", 1: "Ya"}
    with st.form("form"):
        a, b, c = st.columns(3)
        age = a.number_input("Umur (tahun)", 1, 120, 55)
        sex = pilih("Jenis kelamin", {1: "Laki-laki", 0: "Perempuan"}, a)
        cp = pilih("Tipe nyeri dada (cp)", {1: "Typical angina", 2: "Atypical angina",
                                            3: "Non-anginal", 4: "Asymptomatic"}, a)
        trestbps = a.number_input("Tekanan darah istirahat (mm Hg)", 50, 250, 130)
        chol = a.number_input("Kolesterol (mg/dl), kosongkan jika tidak ada", 50, 700, None)
        fbs = pilih("Gula darah puasa > 120 mg/dl", YA_TIDAK, b)
        restecg = pilih("EKG istirahat", {0: "Normal", 1: "Kelainan ST-T",
                                          2: "Hipertrofi ventrikel kiri"}, b)
        thalach = b.number_input("Detak jantung maksimum", 50, 250, 140)
        exang = pilih("Angina saat olahraga", YA_TIDAK, b)
        oldpeak = b.number_input("Oldpeak (depresi ST)", -5.0, 10.0, 1.0, 0.1)
        slope = pilih("Slope ST", {None: "Tidak diketahui", 1: "Naik",
                                   2: "Datar", 3: "Turun"}, c)
        ca = pilih("Jumlah pembuluh darah utama (ca)",
                   {None: "Tidak diketahui", 0: "0", 1: "1", 2: "2", 3: "3"}, c)
        thal = pilih("Thal", {None: "Tidak diketahui", 3: "Normal",
                              6: "Fixed defect", 7: "Reversible defect"}, c)
        kirim = st.form_submit_button("Prediksi")

    if kirim:
        nilai = [age, sex, cp, trestbps, chol, fbs, restecg,
                 thalach, exang, oldpeak, slope, ca, thal]
        baru = pd.DataFrame([nilai], columns=FEATURES).astype(float)
        for col in ["ca", "thal", "chol"]:
            baru[f"{col}_missing"] = baru[col].isna().astype(int)
        kelas = int(model(transform(baru, hasil["prep"]).to_numpy(float))[0])
        if kelas == 0:
            st.success("Hasil prediksi: kelas 0 (tidak terindikasi penyakit jantung)")
        else:
            st.warning(f"Hasil prediksi: kelas {kelas} (terindikasi, tingkat {kelas} dari 4)")
        st.caption("Aplikasi tugas/penelitian, bukan diagnosis medis.")

# ---------- Evaluasi ----------
with tab_eval:
    y_test = hasil["y_test"]
    y_pred = model(hasil["x_te"])
    st.metric("Akurasi test", f"{accuracy_score(y_test, y_pred):.2%}")

    kiri, kanan = st.columns(2)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    report.pop("accuracy", None)
    kiri.subheader("Classification report")
    kiri.dataframe(pd.DataFrame(report).T.round(2))

    cm = confusion_matrix(y_test, y_pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in LABELS:
        for j in LABELS:
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(LABELS)
    ax.set_yticks(LABELS)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    kanan.subheader("Confusion matrix")
    kanan.pyplot(fig)
    plt.close(fig)

    st.subheader("Akurasi cross-validation per k (Euclidean)")
    st.line_chart(hasil["cv"], x="k", y="Akurasi CV")
    st.subheader("Bobot fitur (Weighted KNN)")
    st.bar_chart(hasil["bobot"])

# ---------- Data ----------
with tab_data:
    st.write(f"{len(df)} baris")
    st.dataframe(df)
    st.subheader("Sebaran kelas")
    st.bar_chart(df["num"].value_counts().sort_index())
