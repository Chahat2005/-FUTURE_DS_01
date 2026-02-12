import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# 1) Load
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# 2) Clean
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)

# 3) Basic KPIs
print("Shape:", df.shape)
print("Overall churn %:", round(df["ChurnFlag"].mean() * 100, 2))
print("\nTenure stats by churn:")
print(df.groupby("Churn")["tenure"].agg(["mean", "median"]).round(2))

# 4) Segment churn tables
for col in ["Contract", "PaymentMethod", "InternetService", "PaperlessBilling", "SeniorCitizen", "Partner", "Dependents"]:
    t = df.groupby(col)["ChurnFlag"].agg(["count", "mean"]).sort_values("mean", ascending=False)
    t["mean"] = (t["mean"] * 100).round(2)
    print(f"\n{col} churn table:")
    print(t)

# 5) Service-level effect
services = ["OnlineSecurity", "TechSupport", "OnlineBackup", "DeviceProtection", "StreamingTV", "StreamingMovies"]
for col in services:
    t = df.groupby(col)["ChurnFlag"].mean().mul(100).round(2).sort_values(ascending=False)
    print(f"\n{col} churn %:")
    print(t)

# 6) Tenure cohort (proxy)
df["tenure_band"] = pd.cut(df["tenure"], bins=[-1,3,6,12,24,48,72], labels=["0-3","4-6","7-12","13-24","25-48","49-72"])
cohort = pd.pivot_table(df, index="tenure_band", columns="Contract", values="ChurnFlag", aggfunc="mean", observed=False) * 100
print("\nTenure x Contract churn cohort (%):")
print(cohort.round(2))

# 7) Top risky combos
seg = (df.groupby(["Contract","InternetService","PaymentMethod"])["ChurnFlag"]
       .agg(["count","mean"])
       .query("count >= 80")
       .sort_values("mean", ascending=False)
       .head(10))
seg["mean"] = (seg["mean"] * 100).round(2)
print("\nTop risky segments:")
print(seg)

# 8) Retention curve proxy (share retained >= N months)
for m in [1,3,6,12,24,36,48,60]:
    print(f"Retention >= {m} months (%):", round((df['tenure'] >= m).mean() * 100, 2))

# 9) Revenue-at-risk proxy
total_mrr = df["MonthlyCharges"].sum()
churn_mrr = df.loc[df["ChurnFlag"] == 1, "MonthlyCharges"].sum()
print("\nMonthly revenue share from churned customers (%):", round(churn_mrr / total_mrr * 100, 2))

# 10) Visuals
plt.figure(figsize=(6,4))
sns.barplot(data=df, x="Contract", y="ChurnFlag", estimator=np.mean, errorbar=None)
plt.title("Churn Rate by Contract")
plt.ylabel("Churn Rate")
plt.show()

plt.figure(figsize=(6,4))
sns.barplot(data=df, x="InternetService", y="ChurnFlag", estimator=np.mean, errorbar=None)
plt.title("Churn Rate by Internet Service")
plt.ylabel("Churn Rate")
plt.show()

plt.figure(figsize=(7,4))
sns.heatmap(cohort, annot=True, fmt=".1f", cmap="Reds")
plt.title("Tenure Cohort Churn % by Contract")
plt.show()

