# ============================================================
# DATA ANALYSIS PROGRAM — Univariate & Bivariate Graphs
# Dataset : General Social Survey (GSS) — Simulated Sample
# Variables: Education Level, Marital Status, Health Status, Age
# Explanatory: Education Level  |  Response: Health Status
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

np.random.seed(42)
n = 500

# ── Rebuild dataset (same seed as Program 1) ────────────────
education_options = ['Less than\nHigh School', 'High School\nDiploma',
                     'Some College', "Bachelor's\nDegree", 'Graduate\nDegree']
marital_options   = ['Married', 'Never Married', 'Divorced', 'Widowed', 'Separated']
health_valid      = ['Excellent', 'Good', 'Fair', 'Poor']

education_probs = [0.10, 0.30, 0.25, 0.22, 0.13]
marital_probs   = [0.45, 0.28, 0.14, 0.08, 0.05]
health_probs_v  = [0.26, 0.44, 0.21, 0.09]

health_vals = np.random.choice(health_valid, size=n, p=health_probs_v).tolist()
for i in np.random.choice(range(n), size=25, replace=False):
    health_vals[i] = None

data = pd.DataFrame({
    'education':      np.random.choice(education_options, size=n, p=education_probs),
    'marital_status': np.random.choice(marital_options,   size=n, p=marital_probs),
    'health_status':  health_vals,
    'age':            np.random.randint(18, 90, size=n),
})

# ── Style ────────────────────────────────────────────────────
BLUE_PALETTE = ["#1F3864", "#2F5496", "#4472C4", "#9DC3E6", "#BDD7EE"]
HEALTH_COLORS = {"Excellent": "#1F3864", "Good": "#4472C4",
                 "Fair": "#F4B942",      "Poor": "#C0392B"}
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.3, 'grid.color': '#AAAAAA',
    'axes.labelsize': 11, 'axes.titlesize': 13,
    'xtick.labelsize': 9, 'ytick.labelsize': 9,
})

# ═══════════════════════════════════════════════════════════
# UNIVARIATE GRAPH 1 — Education Level (Bar Chart)
# ═══════════════════════════════════════════════════════════
edu_order = ['Less than\nHigh School','High School\nDiploma','Some College',
             "Bachelor's\nDegree",'Graduate\nDegree']
edu_counts = data['education'].value_counts().reindex(edu_order)
edu_pct    = edu_counts / edu_counts.sum() * 100

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(edu_order, edu_counts.values, color=BLUE_PALETTE, edgecolor='white', linewidth=1.2, width=0.6)
for bar, pct in zip(bars, edu_pct.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 4,
            f'{pct:.1f}%', ha='center', va='bottom', fontsize=9, color='#333333', fontweight='bold')

ax.set_title("Univariate Graph 1: Education Level\n(N = 500, no missing values)",
             fontsize=13, fontweight='bold', color='#1F3864', pad=14)
ax.set_xlabel("Education Level", fontsize=11, labelpad=8)
ax.set_ylabel("Frequency (Count)", fontsize=11, labelpad=8)
ax.set_ylim(0, edu_counts.max() * 1.18)
ax.axhline(edu_counts.mean(), color='#C0392B', linestyle='--', linewidth=1.3, alpha=0.7, label=f'Mean = {edu_counts.mean():.0f}')
ax.legend(fontsize=9, framealpha=0.8)
plt.tight_layout()
plt.savefig('/home/claude/graph1_education.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Graph 1 saved.")

# ═══════════════════════════════════════════════════════════
# UNIVARIATE GRAPH 2 — Age (Histogram with KDE overlay)
# ═══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(data['age'], bins=18, color='#2F5496', edgecolor='white', linewidth=0.8, alpha=0.85, density=True)
data['age'].plot.kde(ax=ax, color='#C0392B', linewidth=2.2, label='KDE (density curve)')

ax.set_title(f"Univariate Graph 2: Age Distribution\n(N = 500  |  Mean = {data['age'].mean():.1f}  |  Median = {data['age'].median():.0f}  |  SD = {data['age'].std():.1f})",
             fontsize=13, fontweight='bold', color='#1F3864', pad=14)
ax.set_xlabel("Age (Years)", fontsize=11, labelpad=8)
ax.set_ylabel("Density", fontsize=11, labelpad=8)
ax.axvline(data['age'].mean(), color='#E67E22', linestyle='--', linewidth=1.5, label=f"Mean = {data['age'].mean():.1f}")
ax.axvline(data['age'].median(), color='#27AE60', linestyle=':', linewidth=1.8, label=f"Median = {data['age'].median():.0f}")
ax.legend(fontsize=9, framealpha=0.8)
plt.tight_layout()
plt.savefig('/home/claude/graph2_age.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Graph 2 saved.")

# ═══════════════════════════════════════════════════════════
# UNIVARIATE GRAPH 3 — Health Status (Horizontal Bar)
# ═══════════════════════════════════════════════════════════
health_order = ['Excellent', 'Good', 'Fair', 'Poor']
health_data  = data['health_status'].dropna()
health_counts = health_data.value_counts().reindex(health_order)
health_pct    = health_counts / health_counts.sum() * 100
colors = [HEALTH_COLORS[h] for h in health_order]

fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.barh(health_order[::-1], health_counts.reindex(health_order[::-1]).values,
               color=colors[::-1], edgecolor='white', linewidth=1.1, height=0.55)
for bar, pct in zip(bars, health_pct.reindex(health_order[::-1]).values):
    ax.text(bar.get_width() + 3, bar.get_y() + bar.get_height()/2,
            f'{pct:.1f}%  (n={int(bar.get_width())})', va='center', fontsize=9.5,
            fontweight='bold', color='#333333')

ax.set_title("Univariate Graph 3: Self-Reported Health Status\n(Valid N = 475  |  Missing = 25)",
             fontsize=13, fontweight='bold', color='#1F3864', pad=14)
ax.set_xlabel("Frequency (Count)", fontsize=11, labelpad=8)
ax.set_xlim(0, health_counts.max() * 1.35)
plt.tight_layout()
plt.savefig('/home/claude/graph3_health.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Graph 3 saved.")

# ═══════════════════════════════════════════════════════════
# BIVARIATE GRAPH — Education Level × Health Status
# (Stacked 100% bar chart — explanatory x response)
# ═══════════════════════════════════════════════════════════
edu_short = {
    'Less than\nHigh School': '< HS',
    'High School\nDiploma':   'HS Diploma',
    'Some College':           'Some College',
    "Bachelor's\nDegree":     "Bachelor's",
    'Graduate\nDegree':       'Graduate'
}
data['edu_short'] = data['education'].map(edu_short)

heatmap_order_edu = ['< HS', 'HS Diploma', 'Some College', "Bachelor's", 'Graduate']
ct = pd.crosstab(data['edu_short'], data['health_status'].dropna())
ct = ct.reindex(heatmap_order_edu).reindex(columns=health_order)
ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100

fig, ax = plt.subplots(figsize=(9, 5.5))
bottom = np.zeros(len(ct_pct))
for health_cat in health_order:
    vals = ct_pct[health_cat].values
    bars = ax.bar(heatmap_order_edu, vals, bottom=bottom,
                  color=HEALTH_COLORS[health_cat], label=health_cat,
                  edgecolor='white', linewidth=0.8, width=0.62)
    for i, (bar, val) in enumerate(zip(bars, vals)):
        if val > 6:
            ax.text(bar.get_x() + bar.get_width()/2,
                    bottom[i] + val/2,
                    f'{val:.1f}%', ha='center', va='center',
                    fontsize=8.5, color='white', fontweight='bold')
    bottom += vals

ax.set_title("Bivariate Graph: Education Level vs. Self-Reported Health Status\n(100% Stacked Bar — Explanatory: Education  |  Response: Health Status)",
             fontsize=12, fontweight='bold', color='#1F3864', pad=14)
ax.set_xlabel("Education Level", fontsize=11, labelpad=8)
ax.set_ylabel("Percentage within Education Group (%)", fontsize=11, labelpad=8)
ax.set_ylim(0, 108)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0f}%'))
ax.legend(title="Health Status", title_fontsize=9, fontsize=9,
          loc='upper right', framealpha=0.9, bbox_to_anchor=(1.0, 1.0))
plt.tight_layout()
plt.savefig('/home/claude/graph4_bivariate.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Graph 4 (bivariate) saved.")
print("All graphs complete.")
