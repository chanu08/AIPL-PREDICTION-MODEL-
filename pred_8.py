import pandas as pd

# ============================================
# LOAD BOTH SUBMISSIONS
# ============================================

sub1 = pd.read_csv("submission_rank1_push.csv")
sub2 = pd.read_csv("submission_top_push.csv")

# ============================================
# PROBABILITY COLUMNS
# ============================================

prob_cols = [
    'A_small',
    'A_big',
    'B_small',
    'B_big'
]

# ============================================
# WEIGHTED ENSEMBLE
# ============================================

# 65% sharpened version
# 35% base strong version

for col in prob_cols:

    sub1[col] = (
        0.65 * sub1[col]
        +
        0.35 * sub2[col]
    )

# ============================================
# RENORMALIZE
# ============================================

sub1[prob_cols] = (
    sub1[prob_cols]
    .div(
        sub1[prob_cols]
        .sum(axis=1),
        axis=0
    )
)

# ============================================
# SAVE
# ============================================

sub1.to_csv(
    "submission_final_ensemble.csv",
    index=False
)

print(sub1.head())

print("\nFINAL ENSEMBLE CREATED")