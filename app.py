import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score

import joblib
import os
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")
st.title("📊 Customer Segmentation using K-Means")
st.markdown("End-to-end segmentation with full customer input & prediction")

@st.cache_data
def load_data():
    return pd.read_csv("customer_segmentation.csv")

df = load_data()

df.drop(columns=['ID', 'Z_CostContact', 'Z_Revenue'], inplace=True)
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], dayfirst=True)
df['Age'] = pd.Timestamp.now().year - df['Year_Birth']
df['Total_Children'] = df['Kidhome'] + df['Teenhome']

spending_cols = [
    'MntWines','MntFruits','MntMeatProducts',
    'MntFishProducts','MntSweetProducts','MntGoldProds'
]
df['Total_Spending'] = df[spending_cols].sum(axis=1)

df['Total_Purchases'] = (
    df['NumWebPurchases'] +
    df['NumStorePurchases'] +
    df['NumCatalogPurchases']
)

df['Web_Conversion_Rate'] = df['NumWebPurchases'] / (df['NumWebVisitsMonth'] + 1)

df['AcceptedAny'] = df[
    ['AcceptedCmp1','AcceptedCmp2','AcceptedCmp3',
     'AcceptedCmp4','AcceptedCmp5','Response']
].sum(axis=1)
df['AcceptedAny'] = (df['AcceptedAny'] > 0).astype(int)

def cap_outliers(series, low=0.01, high=0.99):
    return series.clip(series.quantile(low), series.quantile(high))

df['Income'] = cap_outliers(df['Income'])
df['Total_Spending'] = cap_outliers(df['Total_Spending'])
df['Total_Purchases'] = cap_outliers(df['Total_Purchases'])

df_encoded = pd.get_dummies(
    df,
    columns=['Education', 'Marital_Status'],
    drop_first=True
)

cluster_features = [
    'Age',
    'Income',
    'Recency',
    'Total_Spending',
    'Total_Purchases',
    'Web_Conversion_Rate'
]

X = df_encoded[cluster_features]

os.makedirs("model", exist_ok=True)
SCALER_PATH = "model/scaler.joblib"
KMEANS_PATH = "model/kmeans.joblib"

if os.path.exists(SCALER_PATH):
    scaler = joblib.load(SCALER_PATH)
    X_scaled = scaler.transform(X)
else:
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, SCALER_PATH)

st.sidebar.header("⚙️ Model Controls")
k = st.sidebar.slider("Number of Clusters", 2, 10, 6)

if os.path.exists(KMEANS_PATH):
    kmeans = joblib.load(KMEANS_PATH)
    if kmeans.n_clusters != k:
        kmeans = KMeans(n_clusters=k, random_state=42)
        df_encoded['Cluster'] = kmeans.fit_predict(X_scaled)
        joblib.dump(kmeans, KMEANS_PATH)
    else:
        df_encoded['Cluster'] = kmeans.predict(X_scaled)
else:
    kmeans = KMeans(n_clusters=k, random_state=42)
    df_encoded['Cluster'] = kmeans.fit_predict(X_scaled)
    joblib.dump(kmeans, KMEANS_PATH)

sil_score = silhouette_score(X_scaled, df_encoded['Cluster'])

c1, c2, c3 = st.columns(3)
c1.metric("Customers", df.shape[0])
c2.metric("Clusters", k)
c3.metric("Silhouette", round(sil_score, 3))

st.divider()

pca = PCA(n_components=2)
pca_data = pca.fit_transform(X_scaled)
df_encoded['PCA1'], df_encoded['PCA2'] = pca_data[:,0], pca_data[:,1]

fig, ax = plt.subplots(figsize=(8,5))
sns.scatterplot(
    data=df_encoded,
    x='PCA1', y='PCA2',
    hue='Cluster',
    palette='tab10',
    alpha=0.7,
    ax=ax
)
ax.set_title("Customer Segmentation (PCA)")
st.pyplot(fig)

st.subheader("🧠 Cluster Profile (Averages)")
profile = df_encoded.groupby('Cluster')[cluster_features].mean().round(2)
st.dataframe(profile, use_container_width=True)

st.divider()
st.header("🧍 New Customer – Full Detail Entry")

with st.form("customer_form"):

    Year_Birth = st.number_input("Year of Birth", 1900, 2025, 1990)
    Income = st.number_input("Income", 0, 1000000, 50000)
    Education = st.selectbox("Education", df['Education'].unique())
    Marital_Status = st.selectbox("Marital Status", df['Marital_Status'].unique())
    Kidhome = st.number_input("Kids at Home", 0, 5, 0)
    Teenhome = st.number_input("Teenagers at Home", 0, 5, 0)
    Recency = st.number_input("Recency (days)", 0, 365, 30)

    MntWines = st.number_input("Wine Spending", 0, 100000, 200)
    MntFruits = st.number_input("Fruit Spending", 0, 100000, 50)
    MntMeatProducts = st.number_input("Meat Spending", 0, 100000, 300)
    MntFishProducts = st.number_input("Fish Spending", 0, 100000, 80)
    MntSweetProducts = st.number_input("Sweet Spending", 0, 100000, 40)
    MntGoldProds = st.number_input("Gold Spending", 0, 100000, 100)

    NumWebPurchases = st.number_input("Web Purchases", 0, 500, 10)
    NumCatalogPurchases = st.number_input("Catalog Purchases", 0, 500, 5)
    NumStorePurchases = st.number_input("Store Purchases", 0, 500, 8)
    NumWebVisitsMonth = st.number_input("Web Visits per Month", 0, 100, 5)

    AcceptedCmp1 = st.checkbox("Accepted Campaign 1")
    AcceptedCmp2 = st.checkbox("Accepted Campaign 2")
    AcceptedCmp3 = st.checkbox("Accepted Campaign 3")
    AcceptedCmp4 = st.checkbox("Accepted Campaign 4")
    AcceptedCmp5 = st.checkbox("Accepted Campaign 5")
    Response = st.checkbox("Accepted Last Campaign")

    submit = st.form_submit_button("Predict Cluster")

if submit:
    user_raw = pd.DataFrame([{
        'Year_Birth': Year_Birth,
        'Income': Income,
        'Education': Education,
        'Marital_Status': Marital_Status,
        'Kidhome': Kidhome,
        'Teenhome': Teenhome,
        'Recency': Recency,
        'MntWines': MntWines,
        'MntFruits': MntFruits,
        'MntMeatProducts': MntMeatProducts,
        'MntFishProducts': MntFishProducts,
        'MntSweetProducts': MntSweetProducts,
        'MntGoldProds': MntGoldProds,
        'NumWebPurchases': NumWebPurchases,
        'NumCatalogPurchases': NumCatalogPurchases,
        'NumStorePurchases': NumStorePurchases,
        'NumWebVisitsMonth': NumWebVisitsMonth,
        'AcceptedCmp1': int(AcceptedCmp1),
        'AcceptedCmp2': int(AcceptedCmp2),
        'AcceptedCmp3': int(AcceptedCmp3),
        'AcceptedCmp4': int(AcceptedCmp4),
        'AcceptedCmp5': int(AcceptedCmp5),
        'Response': int(Response)
    }])

  
    user_raw['Age'] = pd.Timestamp.now().year - user_raw['Year_Birth']
    user_raw['Total_Children'] = user_raw['Kidhome'] + user_raw['Teenhome']
    user_raw['Total_Spending'] = user_raw[spending_cols].sum(axis=1)
    user_raw['Total_Purchases'] = (
        user_raw['NumWebPurchases'] +
        user_raw['NumStorePurchases'] +
        user_raw['NumCatalogPurchases']
    )
    user_raw['Web_Conversion_Rate'] = user_raw['NumWebPurchases'] / (user_raw['NumWebVisitsMonth'] + 1)

    user_encoded = pd.get_dummies(user_raw)
    user_encoded = user_encoded.reindex(columns=df_encoded.columns, fill_value=0)

    user_scaled = scaler.transform(user_encoded[cluster_features])
    user_cluster = kmeans.predict(user_scaled)[0]

    st.success(f"🎯 Customer belongs to **Cluster {user_cluster}**")

    st.subheader("📊 Cluster Characteristics")
    st.dataframe(profile.loc[user_cluster].to_frame("Average"))

st.caption("Full-column input • joblib persistence • interview-ready")
