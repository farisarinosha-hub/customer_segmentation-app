import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

INCOME = "Annual Income (k$)"
SCORE = "Spending Score (1-100)"

st.set_page_config(page_title="Customer Segmentation", page_icon="🛍️", layout="wide")

# ---------- Header ----------
st.title("🛍️ Customer Segmentation Dashboard")
st.markdown(
    "Group customers based on **income** and **purchasing behaviour** "
    "using **K-Means clustering**, so a business can understand its customer types "
    "and target them better."
)

# ---------- Sidebar ----------
st.sidebar.header("⚙️ Settings")
k = st.sidebar.slider("Number of clusters (k)", 2, 10, 5)
st.sidebar.caption("Dataset: Mall Customers (income and spending score).")


# ---------- Load data ----------
@st.cache_data
def load_data():
    return pd.read_csv("Mall_Customers.csv")


df = load_data()

if INCOME not in df.columns or SCORE not in df.columns:
    st.error(f"The data must contain the columns '{INCOME}' and '{SCORE}'.")
    st.stop()

X = df[[INCOME, SCORE]]
scaler = StandardScaler().fit(X)
X_scaled = scaler.transform(X)


# ---------- Model ----------
@st.cache_data
def run_kmeans(data, n_clusters):
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(data)
    return model, labels


model, labels = run_kmeans(X_scaled, k)
df["Cluster"] = labels


# ---------- Name each cluster ----------
def name_cluster(income, score):
    inc = "High income" if income >= X[INCOME].median() else "Low income"
    spe = "high spending" if score >= X[SCORE].median() else "low spending"
    return f"{inc}, {spe}"


centers = df.groupby("Cluster")[[INCOME, SCORE]].mean()
names = {c: f"Cluster {c}: {name_cluster(r[INCOME], r[SCORE])}" for c, r in centers.iterrows()}
df["Segment"] = df["Cluster"].map(names)

sil = silhouette_score(X_scaled, labels)

# ---------- Key numbers ----------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{len(df)}")
c2.metric("Average income", f"{df[INCOME].mean():.1f} k$")
c3.metric("Average spending score", f"{df[SCORE].mean():.1f}")
c4.metric("Silhouette score", f"{sil:.2f}", help="Closer to 1 means better separated clusters")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Overview", "🎯 Segments", "📈 Elbow method", "🔮 Predict"]
)

# ---------- Tab 1: Overview ----------
with tab1:
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Dataset preview")
        st.dataframe(df.drop(columns=["Segment"]).head(10), width="stretch")
    with right:
        st.subheader("Customers by segment")
        counts = df["Segment"].value_counts().sort_index()
        fig, ax = plt.subplots()
        ax.barh(counts.index, counts.values, color="#4C78A8")
        ax.set_xlabel("Number of customers")
        ax.invert_yaxis()
        st.pyplot(fig)

# ---------- Tab 2: Segments ----------
with tab2:
    st.subheader("Customer segments")
    fig, ax = plt.subplots(figsize=(9, 5))
    scatter = ax.scatter(
        df[INCOME], df[SCORE], c=df["Cluster"], cmap="tab10", s=50, alpha=0.8
    )
    centers_scaled = scaler.inverse_transform(model.cluster_centers_)
    ax.scatter(
        centers_scaled[:, 0], centers_scaled[:, 1],
        c="black", marker="X", s=250, label="Centroids"
    )
    ax.set_xlabel(INCOME)
    ax.set_ylabel(SCORE)
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)

    st.subheader("Segment summary")
    summary = (
        df.groupby("Segment")
        .agg(
            Customers=("Cluster", "count"),
            Avg_Income=(INCOME, "mean"),
            Avg_Spending=(SCORE, "mean"),
        )
        .round(1)
    )
    st.dataframe(summary, width="stretch")

    st.download_button(
        "⬇️ Download segmented data (CSV)",
        df.drop(columns=["Cluster"]).to_csv(index=False),
        file_name="customers_with_segments.csv",
        mime="text/csv",
    )

# ---------- Tab 3: Elbow ----------
with tab3:
    st.subheader("Choosing the number of clusters")
    st.write(
        "The **elbow method** plots the inertia (how tightly points group around "
        "their centre) for different values of k. The point where the curve bends "
        "like an elbow is a good choice for k."
    )

    @st.cache_data
    def elbow(data):
        ks = list(range(2, 11))
        inertias = [
            KMeans(n_clusters=i, random_state=42, n_init=10).fit(data).inertia_
            for i in ks
        ]
        sils = [
            silhouette_score(
                data, KMeans(n_clusters=i, random_state=42, n_init=10).fit_predict(data)
            )
            for i in ks
        ]
        return ks, inertias, sils

    ks, inertias, sils = elbow(X_scaled)
    e1, e2 = st.columns(2)
    with e1:
        fig, ax = plt.subplots()
        ax.plot(ks, inertias, marker="o")
        ax.axvline(k, color="red", linestyle="--", label=f"Selected k = {k}")
        ax.set_xlabel("Number of clusters (k)")
        ax.set_ylabel("Inertia")
        ax.set_title("Elbow plot")
        ax.legend()
        st.pyplot(fig)
    with e2:
        fig, ax = plt.subplots()
        ax.plot(ks, sils, marker="o", color="green")
        ax.axvline(k, color="red", linestyle="--")
        ax.set_xlabel("Number of clusters (k)")
        ax.set_ylabel("Silhouette score")
        ax.set_title("Silhouette score")
        st.pyplot(fig)

# ---------- Tab 4: Predict ----------
with tab4:
    st.subheader("Predict a new customer's segment")
    p1, p2 = st.columns(2)
    income = p1.number_input(INCOME, 0, 300, 50)
    score = p2.number_input(SCORE, 1, 100, 50)
    if st.button("Predict segment", type="primary"):
        pred = model.predict(scaler.transform(pd.DataFrame([[income, score]], columns=[INCOME, SCORE])))[0]
        st.success(f"This customer belongs to **{names[pred]}**")