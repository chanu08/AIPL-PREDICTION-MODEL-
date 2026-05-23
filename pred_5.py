# ============================================
# AIPL 2026 - BLENDED FINAL SUBMISSION
# BEST PRACTICAL KAGGLE STRATEGY
# ============================================

# BLENDS:
# --------------------------------------------
# 1. submission_dynamic_margin.csv
# 2. submission_top_push.csv
#
# Weighted blend:
# 75% dynamic
# 25% top_push
#
# WHY?
# --------------------------------------------
# Reduces variance
# Improves calibration
# Smooths extreme mistakes
# Often improves log-loss
# ============================================


# ============================================
# IMPORTS
# ============================================

import pandas as pd


# ============================================
# LOAD SUBMISSIONS
# ============================================

dynamic_df = pd.read_csv(
    "submission_dynamic_margin.csv"
)

top_push_df = pd.read_csv(
    "submission_top_push.csv"
)

print("=" * 60)
print("FILES LOADED")
print("=" * 60)

print(dynamic_df.shape)
print(top_push_df.shape)


# ============================================
# CHECK MATCH IDs
# ============================================

assert all(
    dynamic_df['match_id'] ==
    top_push_df['match_id']
)

print("\nMATCH IDs VERIFIED")


# ============================================
# BLEND WEIGHTS
# ============================================

W1 = 0.75
W2 = 0.25


# ============================================
# CREATE BLEND
# ============================================

blend_df = pd.DataFrame()

blend_df['match_id'] = dynamic_df['match_id']

prob_cols = [
    'A_small',
    'A_big',
    'B_small',
    'B_big'
]

for col in prob_cols:

    blend_df[col] = (

        W1 * dynamic_df[col] +

        W2 * top_push_df[col]
    )


# ============================================
# NORMALIZE
# ============================================

blend_df[prob_cols] = (
    blend_df[prob_cols]
    .div(
        blend_df[prob_cols]
        .sum(axis=1),
        axis=0
    )
)


# ============================================
# CHECK
# ============================================

blend_df['prob_sum'] = (
    blend_df[prob_cols]
    .sum(axis=1)
)

print("\n")
print("=" * 60)
print("PROBABILITY CHECK")
print("=" * 60)

print(blend_df['prob_sum'].head())


# ============================================
# REMOVE TEMP
# ============================================

blend_df = blend_df.drop(
    columns=['prob_sum']
)


# ============================================
# SAVE
# ============================================

blend_df.to_csv(
    "submission_blended.csv",
    index=False
)

print("\n")
print("=" * 60)
print("BLENDED SUBMISSION CREATED")
print("=" * 60)

print(blend_df.head())

print("\nTOTAL ROWS:", len(blend_df))


# ============================================
# OPTIONAL EXTRA BLENDS
# ============================================

# You can also try:
#
# 0.80 / 0.20
# 0.70 / 0.30
# 0.85 / 0.15
#
# Sometimes tiny changes help leaderboard.
# ============================================