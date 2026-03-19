import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from scipy.stats import norm, lognorm, gamma, kstest, anderson
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# -----------------------------
# SETUP
# -----------------------------
os.makedirs("plots", exist_ok=True)

file_path = "vehicle_distances.xlsx"

# -----------------------------
# LOAD DATA
# -----------------------------
df_summary = pd.read_excel(file_path, sheet_name="Vehicle_Summary")

# Create travel time
df_summary['travel_time'] = df_summary['Duration_s']

# Clean data (IMPORTANT)
df = df_summary.copy()
df = df[np.isfinite(df['travel_time'])]
df = df[df['travel_time'] > 0]

print("Invalid travel time removed:", len(df_summary) - len(df))

# -----------------------------
# BASIC VARIABLES
# -----------------------------
data = df['travel_time']
distance = df['Total_Distance_px']

# -----------------------------
# RELIABILITY METRICS
# -----------------------------
mean_tt = data.mean()
std_tt = data.std()
var_tt = data.var()
p95 = np.percentile(data, 95)
p5 = np.percentile(data, 5)

buffer_index = (p95 - mean_tt) / mean_tt
tti = mean_tt / p5
pti = p95 / p5

reliability_df = pd.DataFrame({
    "Metric": [
        "Mean Travel Time",
        "Std Dev",
        "Variance",
        "95th Percentile",
        "Free Flow (5th percentile)",
        "Buffer Index",
        "TTI",
        "PTI"
    ],
    "Value": [
        mean_tt, std_tt, var_tt, p95, p5, buffer_index, tti, pti
    ]
})

# -----------------------------
# DISTRIBUTION FITTING
# -----------------------------
data_fit = data[data > 0]

# Normal
mu, std = norm.fit(data_fit)
logL_norm = np.sum(norm.logpdf(data_fit, mu, std))
AIC_norm = 2*2 - 2*logL_norm
BIC_norm = 2*np.log(len(data_fit)) - 2*logL_norm

# Lognormal
shape, loc, scale = lognorm.fit(data_fit, floc=0)
logL_lognorm = np.sum(lognorm.logpdf(data_fit, shape, loc, scale))
AIC_lognorm = 2*3 - 2*logL_lognorm
BIC_lognorm = 3*np.log(len(data_fit)) - 2*logL_lognorm

# Gamma
shape_g, loc_g, scale_g = gamma.fit(data_fit, floc=0)
logL_gamma = np.sum(gamma.logpdf(data_fit, shape_g, loc_g, scale_g))
AIC_gamma = 2*3 - 2*logL_gamma
BIC_gamma = 3*np.log(len(data_fit)) - 2*logL_gamma

dist_df = pd.DataFrame({
    "Distribution": ["Normal", "Lognormal", "Gamma"],
    "AIC": [AIC_norm, AIC_lognorm, AIC_gamma],
    "BIC": [BIC_norm, BIC_lognorm, BIC_gamma]
})

# -----------------------------
# GOODNESS OF FIT TESTS
# -----------------------------
ks_results = pd.DataFrame({
    "Distribution": ["Normal", "Lognormal", "Gamma"],
    "KS Statistic": [
        kstest(data_fit, 'norm', args=(mu, std))[0],
        kstest(data_fit, 'lognorm', args=(shape, loc, scale))[0],
        kstest(data_fit, 'gamma', args=(shape_g, loc_g, scale_g))[0]
    ],
    "p-value": [
        kstest(data_fit, 'norm', args=(mu, std))[1],
        kstest(data_fit, 'lognorm', args=(shape, loc, scale))[1],
        kstest(data_fit, 'gamma', args=(shape_g, loc_g, scale_g))[1]
    ]
})

ad_stat = anderson(data_fit)

# -----------------------------
# DISTRIBUTION PLOT
# -----------------------------
plt.figure(figsize=(10,6))
count, bins, _ = plt.hist(data_fit, bins=30, density=True, alpha=0.6)

x = np.linspace(min(data_fit), max(data_fit), 1000)

plt.plot(x, norm.pdf(x, mu, std),
         label=f'Normal: μ={mu:.2f}, σ={std:.2f}')

plt.plot(x, lognorm.pdf(x, shape, loc, scale),
         label=f'Lognormal: shape={shape:.2f}')

plt.plot(x, gamma.pdf(x, shape_g, loc_g, scale_g),
         label=f'Gamma: shape={shape_g:.2f}')

plt.title("Travel Time Distribution with Fitted Curves")
plt.xlabel("Travel Time (s)")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.savefig("plots/distribution.png", dpi=300)
plt.show()

# -----------------------------
# REGRESSION (MULTI-CLASS)
# -----------------------------
reg_results = []

plt.figure(figsize=(8,6))

for vtype in df['Vehicle_Type'].unique():
    sub = df[df['Vehicle_Type'] == vtype]
    
    if len(sub) < 5:
        continue
    
    X = sub[['Total_Distance_px']]
    y = sub['travel_time']
    
    model = LinearRegression()
    model.fit(X, y)
    
    y_pred = model.predict(X)
    
    r2 = r2_score(y, y_pred)
    mae = mean_absolute_error(y, y_pred)
    
    reg_results.append([vtype, model.coef_[0], model.intercept_, r2, mae])
    
    plt.scatter(X, y, label=vtype, alpha=0.5)
    plt.plot(X, y_pred)

plt.title("Actual vs Predicted Travel Time")
plt.xlabel("Distance (px)")
plt.ylabel("Travel Time (s)")
plt.legend()
plt.tight_layout()
plt.savefig("plots/regression.png", dpi=300)
plt.show()

reg_df = pd.DataFrame(reg_results,
                      columns=["Vehicle_Type", "Slope", "Intercept", "R2", "MAE"])

# -----------------------------
# BOXPLOT (OVERALL)
# -----------------------------
plt.figure(figsize=(8,5))
plt.boxplot(data_fit)
plt.title("Boxplot of Travel Time")
plt.ylabel("Travel Time (s)")
plt.tight_layout()
plt.savefig("plots/boxplot_overall.png", dpi=300)
plt.show()

# -----------------------------
# BOXPLOT BY VEHICLE TYPE
# -----------------------------
plt.figure(figsize=(12,6))
df.boxplot(column='travel_time', by='Vehicle_Type', rot=45)
plt.title("Travel Time by Vehicle Type")
plt.suptitle("")
plt.ylabel("Travel Time (s)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("plots/boxplot_by_vehicle.png", dpi=300)
plt.show()

# -----------------------------
# VIOLIN PLOT
# -----------------------------
plt.figure(figsize=(12,6))
sns.violinplot(x='Vehicle_Type', y='travel_time', data=df)
plt.xticks(rotation=45, ha='right')
plt.title("Violin Plot of Travel Time by Vehicle Type")
plt.tight_layout()
plt.savefig("plots/violin.png", dpi=300)
plt.show()

# -----------------------------
# SAVE TO EXCEL
# -----------------------------
with pd.ExcelWriter("advanced_travel_time_analysis.xlsx") as writer:
    reliability_df.to_excel(writer, sheet_name="Reliability", index=False)
    dist_df.to_excel(writer, sheet_name="Distribution_Fit", index=False)
    ks_results.to_excel(writer, sheet_name="KS_Test", index=False)
    reg_df.to_excel(writer, sheet_name="Regression", index=False)

print("Saved to advanced_travel_time_analysis.xlsx")