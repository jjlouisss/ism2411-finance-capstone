# ISM2411 CAPSTONE
#
# Project: Finance Dataset Analysis
# Author: Joachim Louis
# Date: December 2026
#
# ── BUSINESS QUESTIONS ───────────────────────────────────────
#
# - Which industries generate the highest total loan profit?
#
# - Which Florida region has the highest loan default rate?
#
# - How does a borrower's credit score relate to loan defaults?
#
# - Which industries have the highest average loan amounts?

# 1

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "capstone_finance.csv"

df = pd.read_csv(DATA_FILE)
print("RAW DATASET")
print("Raw shape:", df.shape)
print("\nFirst five rows:")
print(df.head())
print("\nDataset information:")
df.info()
print("\nMissing values:")
print(df.isnull().sum())
print("\nDuplicate rows:")
print(df.duplicated().sum())

#2
print("\nIndustry Values:")
print(sorted(df["Industry"].unique()))
print("\nLoan Status Values:")
print(df["Loan Status"].value_counts())
print("\nRegion Values:")
print(df["Region"].value_counts(dropna=False))
print("\nLoan Amount Examples:")
print(df["Loan Amount"].head(10).tolist())

#3 
print("\nProfit Examples:")
print(df["Profit"].head(10).tolist())
dates = pd.to_datetime(df["Application Date"], errors="coerce")
invalid_dates = df["Application Date"].notna() & dates.isna()
print("\nInvalid Dates:", invalid_dates.sum())

#3
df_clean = df.copy()
# Remove exact duplicate rows to prevent counting the same loan twice
df_clean = df_clean.drop_duplicates().copy()
df_clean["Industry"] = (
    df_clean["Industry"]
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
    .str.title()
)
df_clean["Industry"] = df_clean["Industry"].replace({
    "Constrction": "Construction",
    "Resturants": "Restaurants"
})

df_clean["Application Date"] = pd.to_datetime(
    df_clean["Application Date"],
    errors="coerce"
)

df_clean["Region"] = df_clean["Region"].fillna("Unknown")
# Convert loan amounts from dollar strings into numeric values
df_clean["Loan Amount"] = pd.to_numeric(
    df_clean["Loan Amount"].str.replace(r"[$,]", "", regex=True),
    errors="coerce"
)
df_clean["Profit"] = pd.to_numeric(
    df_clean["Profit"].str.replace(r"[$,]", "", regex=True),
    errors="coerce"
)
print("\nCLEANED DATASET")
print("Cleaned shape:", df_clean.shape)
print("\nRemaining missing values:")
print(df_clean.isnull().sum())
print("\nRemaining duplicate rows:")
print(df_clean.duplicated().sum())
print("\nStandardized industry names:")
print(sorted(df_clean["Industry"].unique()))
print("\nUpdated data types:")
print(df_clean.dtypes)

#Questions
# QUESTION 1:
# Which industries generate the highest total loan profit?

profit_by_industry = (
    df_clean.groupby("Industry")["Profit"]
    .sum()
    .sort_values(ascending=False)
)
print("\nQUESTION 1: TOTAL PROFIT BY INDUSTRY")
print(profit_by_industry)

# QUESTION 2:
# Which Florida region has the highest loan default rate?
regional_data = df_clean[df_clean["Region"] != "Unknown"].copy()
regional_defaults = (
    regional_data.assign(
        Defaulted=regional_data["Loan Status"].eq("Default")
    )
    .groupby("Region")["Defaulted"]
    .agg(["sum", "count", "mean"])
)
regional_defaults["Default Rate (%)"] = (
    regional_defaults["mean"] * 100
)
print("\nQUESTION 2: DEFAULT RATE BY REGION")
print(regional_defaults[["sum", "count", "Default Rate (%)"]]
      .sort_values("Default Rate (%)", ascending=False))

# QUESTION 3:
# How does a borrower's credit score relate to loan defaults?

credit_data = df_clean.dropna(subset=["Credit Score"]).copy()
credit_data["Credit Score Group"] = pd.cut(
    credit_data["Credit Score"],
    bins=[0, 579, 669, 739, 799, 850],
    labels=[
        "Very Poor (0-579)",
        "Fair (580-669)",
        "Good (670-739)",
        "Very Good (740-799)",
        "Excellent (800-850)"
    ]
)
credit_defaults = (
    credit_data.assign(
        Defaulted=credit_data["Loan Status"].eq("Default")
    )
    .groupby("Credit Score Group", observed=False)["Defaulted"]
    .agg(["sum", "count", "mean"])
)
credit_defaults["Default Rate (%)"] = (
    credit_defaults["mean"] * 100
)
print("\nQUESTION 3: DEFAULT RATE BY CREDIT SCORE")
print(credit_defaults[["sum", "count", "Default Rate (%)"]])

# QUESTION 4:
# Which industries have the highest average loan amounts?

average_loan_by_industry = (
    df_clean.groupby("Industry")["Loan Amount"]
    .mean()
    .sort_values(ascending=False)
)

print("\nQUESTION 4: AVERAGE LOAN AMOUNT BY INDUSTRY")
print(average_loan_by_industry)

# Charts
CHART_DIR = PROJECT_DIR / "charts"
CHART_DIR.mkdir(exist_ok=True)
# QUESTION 1 CHART

plt.figure(figsize=(10, 6))
profit_by_industry.sort_values().plot(kind="barh")

plt.title("Total Loan Profit by Industry")
plt.xlabel("Total Profit ($)")
plt.ylabel("Industry")
plt.axvline(x=0, linewidth=1)
plt.tight_layout()
plt.savefig(CHART_DIR / "q1_profit_by_industry.png",
            dpi=150, bbox_inches="tight")
#plt.show()

# QUESTION 2 CHART: 

plt.figure(figsize=(10, 6))
regional_defaults["Default Rate (%)"].sort_values().plot(kind="barh")

plt.title("Loan Default Rate by Florida Region")
plt.xlabel("Default Rate (%)")
plt.ylabel("Florida Region")
plt.tight_layout()
plt.savefig(CHART_DIR / "q2_default_rate_by_region.png",
            dpi=150, bbox_inches="tight")
#plt.show()
# South Florida had the highest default rate at approximately 11.03%.


# QUESTION 3 CHART: Default Rate by Credit Score

plt.figure(figsize=(10, 6))

credit_defaults["Default Rate (%)"].plot(kind="bar")
plt.title("Loan Default Rate by Credit Score")
plt.xlabel("Credit Score Group")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(CHART_DIR / "q3_default_rate_by_credit_score.png",
            dpi=150, bbox_inches="tight")
#plt.show()

# QUESTION 4 CHART: Average Loan Amount by Industry

plt.figure(figsize=(10, 6))
average_loan_by_industry.sort_values().plot(kind="barh")
plt.title("Average Loan Amount by Industry")
plt.xlabel("Average Loan Amount ($)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig(CHART_DIR / "q4_average_loan_by_industry.png",
            dpi=150, bbox_inches="tight")
plt.show()

# Healthcare had the highest average loan amount at approximately $105,367.
