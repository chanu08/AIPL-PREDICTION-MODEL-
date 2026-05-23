# ============================================
# AIPL 2026 - LEAKAGE FREE PIPELINE
# REALISTIC SPORTS FORECAST MODEL
# ============================================

# ============================================
# IMPORTS
# ============================================

import pandas as pd
import numpy as np

from sklearn.metrics import log_loss
from catboost import CatBoostClassifier


# ============================================
# LOAD DATA
# ============================================

train_df = pd.read_csv(
    "train_IPL.csv",
    low_memory=False
)

print("=" * 60)
print("DATASET SHAPE")
print("=" * 60)
print(train_df.shape)

print("\n")

print("=" * 60)
print("TOTAL MATCHES")
print("=" * 60)
print(train_df['Match ID'].nunique())


# ============================================
# CREATE MATCH LEVEL DATASET
# ============================================

print("\n")
print("=" * 60)
print("CREATING MATCH LEVEL DATASET")
print("=" * 60)

basic_info = (
    train_df.groupby('Match ID')
    .agg({
        'Date': 'first',
        'Venue': 'first',
        'Bat First': 'first',
        'Bat Second': 'first',
        'toss_winner': 'first',
        'toss_decision': 'first',
        'match_won_by': 'first',
        'season': 'first',
        'city': 'first'
    })
    .reset_index()
)

match_df = basic_info.copy()

print("Basic Match Shape:", match_df.shape)


# ============================================
# DATE PROCESSING
# ============================================

match_df['Date'] = pd.to_datetime(
    match_df['Date']
)

match_df = match_df.sort_values(
    'Date'
).reset_index(drop=True)


# ============================================
# CREATE TARGET LABELS
# ============================================

print("\n")
print("=" * 60)
print("CREATING TARGET LABELS")
print("=" * 60)


# --------------------------------------------
# GET FINAL MATCH RESULTS
# --------------------------------------------

final_scores = (
    train_df.groupby(['Match ID', 'Innings'])
    .agg({
        'Innings Runs': 'max',
        'Innings Wickets': 'max'
    })
    .reset_index()
)

# --------------------------------------------
# FIRST INNINGS
# --------------------------------------------

first_innings = (
    final_scores[final_scores['Innings'] == 1]
    .copy()
)

first_innings.columns = [
    'Match ID',
    'Innings',
    'first_runs',
    'first_wickets'
]

# --------------------------------------------
# SECOND INNINGS
# --------------------------------------------

second_innings = (
    final_scores[final_scores['Innings'] == 2]
    .copy()
)

second_innings.columns = [
    'Match ID',
    'Innings',
    'second_runs',
    'second_wickets'
]

# --------------------------------------------
# MERGE
# --------------------------------------------

target_df = first_innings.merge(
    second_innings,
    on='Match ID',
    how='left'
)

match_df = match_df.merge(
    target_df[
        [
            'Match ID',
            'first_runs',
            'second_runs',
            'second_wickets'
        ]
    ],
    on='Match ID',
    how='left'
)


# ============================================
# CREATE TARGET
# ============================================

def create_target(row):

    winner = row['match_won_by']

    first_team = row['Bat First']

    first_runs = row['first_runs']
    second_runs = row['second_runs']

    run_margin = abs(first_runs - second_runs)

    wickets_left = 10 - row['second_wickets']

    # ----------------------------------------
    # BAT FIRST TEAM WON
    # ----------------------------------------

    if winner == first_team:

        if run_margin <= 20:
            return 'A_small'
        else:
            return 'A_big'

    # ----------------------------------------
    # CHASING TEAM WON
    # ----------------------------------------

    else:

        if wickets_left <= 5:
            return 'B_small'
        else:
            return 'B_big'


match_df['target'] = match_df.apply(
    create_target,
    axis=1
)

print(match_df['target'].value_counts())


# ============================================
# REMOVE LEAKAGE COLUMNS
# ============================================

match_df = match_df.drop(
    columns=[
        'first_runs',
        'second_runs',
        'second_wickets'
    ]
)


# ============================================
# CREATE TEAM WIN FEATURES
# ============================================

print("\n")
print("=" * 60)
print("CREATING RECENT FORM FEATURES")
print("=" * 60)

# --------------------------------------------
# TEAM WON?
# --------------------------------------------

match_df['bat_first_win'] = (
    match_df['match_won_by'] ==
    match_df['Bat First']
).astype(int)

match_df['bat_second_win'] = (
    match_df['match_won_by'] ==
    match_df['Bat Second']
).astype(int)


# ============================================
# RECENT WIN RATE
# ============================================

match_df['bat_first_recent_win_rate'] = (
    match_df.groupby('Bat First')['bat_first_win']
    .transform(
        lambda x: (
            x.shift(1)
            .rolling(5, min_periods=1)
            .mean()
        )
    )
)

match_df['bat_second_recent_win_rate'] = (
    match_df.groupby('Bat Second')['bat_second_win']
    .transform(
        lambda x: (
            x.shift(1)
            .rolling(5, min_periods=1)
            .mean()
        )
    )
)

# --------------------------------------------
# FILL MISSING
# --------------------------------------------

match_df['bat_first_recent_win_rate'] = (
    match_df['bat_first_recent_win_rate']
    .fillna(0.5)
)

match_df['bat_second_recent_win_rate'] = (
    match_df['bat_second_recent_win_rate']
    .fillna(0.5)
)


# ============================================
# VENUE HISTORICAL FEATURES
# ============================================

print("\n")
print("=" * 60)
print("CREATING VENUE FEATURES")
print("=" * 60)

# --------------------------------------------
# VENUE WIN RATE FOR BAT FIRST
# --------------------------------------------

venue_stats = (
    match_df.groupby('Venue')['bat_first_win']
    .mean()
    .reset_index()
)

venue_stats.columns = [
    'Venue',
    'venue_bat_first_win_rate'
]

match_df = match_df.merge(
    venue_stats,
    on='Venue',
    how='left'
)


# ============================================
# TOSS FEATURES
# ============================================

print("\n")
print("=" * 60)
print("CREATING TOSS FEATURES")
print("=" * 60)

match_df['toss_winner_is_bat_first'] = (
    match_df['toss_winner'] ==
    match_df['Bat First']
).astype(int)

match_df['choose_bat_first'] = (
    match_df['toss_decision'] ==
    'bat'
).astype(int)


# ============================================
# HANDLE MISSING VALUES
# ============================================

match_df = match_df.fillna(0)


# ============================================
# FEATURE SELECTION
# ============================================

print("\n")
print("=" * 60)
print("SELECTING FEATURES")
print("=" * 60)

feature_cols = [

    # ----------------------------------------
    # BASIC MATCH INFO
    # ----------------------------------------

    'Venue',
    'Bat First',
    'Bat Second',

    'toss_winner',
    'toss_decision',

    'city',
    'season',

    # ----------------------------------------
    # TEAM FORM
    # ----------------------------------------

    'bat_first_recent_win_rate',
    'bat_second_recent_win_rate',

    # ----------------------------------------
    # VENUE
    # ----------------------------------------

    'venue_bat_first_win_rate',

    # ----------------------------------------
    # TOSS FEATURES
    # ----------------------------------------

    'toss_winner_is_bat_first',
    'choose_bat_first'
]

X = match_df[feature_cols]
y = match_df['target']

print("Feature Shape:", X.shape)


# ============================================
# CHRONOLOGICAL SPLIT
# ============================================

print("\n")
print("=" * 60)
print("TRAIN VALID SPLIT")
print("=" * 60)

split_index = int(len(match_df) * 0.8)

X_train = X.iloc[:split_index]
X_valid = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_valid = y.iloc[split_index:]

print("Train Shape:", X_train.shape)
print("Valid Shape:", X_valid.shape)


# ============================================
# CATEGORICAL FEATURES
# ============================================

cat_features = [
    'Venue',
    'Bat First',
    'Bat Second',

    'toss_winner',
    'toss_decision',

    'city',
    'season'
]


# ============================================
# TRAIN CATBOOST
# ============================================

print("\n")
print("=" * 60)
print("TRAINING CATBOOST")
print("=" * 60)

model = CatBoostClassifier(
    iterations=500,
    learning_rate=0.03,
    depth=6,

    loss_function='MultiClass',

    eval_metric='MultiClass',

    verbose=100,

    random_seed=42
)

model.fit(
    X_train,
    y_train,

    cat_features=cat_features,

    eval_set=(X_valid, y_valid),

    use_best_model=True
)


# ============================================
# VALIDATION
# ============================================

print("\n")
print("=" * 60)
print("VALIDATION")
print("=" * 60)

valid_probs = model.predict_proba(X_valid)

score = log_loss(
    y_valid,
    valid_probs
)

print("Validation Log Loss:", score)


# ============================================
# CLASS ORDER
# ============================================

print("\n")
print("=" * 60)
print("CLASS ORDER")
print("=" * 60)

print(model.classes_)


# ============================================
# FEATURE IMPORTANCE
# ============================================

print("\n")
print("=" * 60)
print("FEATURE IMPORTANCE")
print("=" * 60)

importance_df = pd.DataFrame({
    'feature': feature_cols,
    'importance': model.feature_importances_
})

importance_df = importance_df.sort_values(
    'importance',
    ascending=False
)

print(importance_df)


# ============================================
# SAVE MATCH DATASET
# ============================================

match_df.to_csv(
    "match_level_dataset.csv",
    index=False
)

print("\n")
print("=" * 60)
print("MATCH LEVEL DATASET SAVED")
print("=" * 60)


# ============================================
# LOAD TEST DATA
# ============================================

print("\n")
print("=" * 60)
print("LOADING TEST DATA")
print("=" * 60)

test_df = pd.read_csv("schedule.csv")

print(test_df.head())


# ============================================
# PIPELINE COMPLETE
# ============================================

print("\n")
print("=" * 60)
print("PIPELINE COMPLETED SUCCESSFULLY")
print("=" * 60)


# ============================================
# LOAD TEST DATA
# ============================================

print("\n")
print("=" * 60)
print("LOADING TEST DATA")
print("=" * 60)

test_df = pd.read_csv("schedule.csv")

print(test_df.head())


# ============================================
# CREATE TWO SCENARIOS
# ============================================

# --------------------------------------------
# SCENARIO 1
# Team1 bats first
# --------------------------------------------

scenario1 = pd.DataFrame()

scenario1['Venue'] = test_df['venue']
scenario1['city'] = test_df['city']

scenario1['Bat First'] = test_df['team1']
scenario1['Bat Second'] = test_df['team2']

scenario1['toss_winner'] = test_df['team1']
scenario1['toss_decision'] = 'bat'

scenario1['season'] = '2026'

# --------------------------------------------
# SCENARIO 2
# Team2 bats first
# --------------------------------------------

scenario2 = pd.DataFrame()

scenario2['Venue'] = test_df['venue']
scenario2['city'] = test_df['city']

scenario2['Bat First'] = test_df['team2']
scenario2['Bat Second'] = test_df['team1']

scenario2['toss_winner'] = test_df['team2']
scenario2['toss_decision'] = 'bat'

scenario2['season'] = '2026'


# ============================================
# ADD HISTORICAL FEATURES
# ============================================

global_recent_win = (
    match_df['bat_first_recent_win_rate']
    .mean()
)

global_venue_rate = (
    match_df['venue_bat_first_win_rate']
    .mean()
)

for df in [scenario1, scenario2]:

    df['bat_first_recent_win_rate'] = global_recent_win

    df['bat_second_recent_win_rate'] = global_recent_win

    df['venue_bat_first_win_rate'] = global_venue_rate

    df['toss_winner_is_bat_first'] = 1

    df['choose_bat_first'] = 1


# ============================================
# MATCH TRAIN FEATURE ORDER
# ============================================

scenario1 = scenario1[feature_cols]
scenario2 = scenario2[feature_cols]


# ============================================
# PREDICT BOTH SCENARIOS
# ============================================

probs1 = model.predict_proba(scenario1)
probs2 = model.predict_proba(scenario2)


# ============================================
# AVERAGE PROBABILITIES
# ============================================

final_probs = (
    probs1 + probs2
) / 2


# ============================================
# CREATE SUBMISSION
# ============================================

submission = pd.DataFrame({
    'match_id': test_df['match_id'],
    'A_small': final_probs[:, 1],
    'A_big': final_probs[:, 0],
    'B_small': final_probs[:, 3],
    'B_big': final_probs[:, 2]
})


# ============================================
# CHECK PROBABILITY SUM
# ============================================

submission['prob_sum'] = (
    submission[
        ['A_small', 'A_big', 'B_small', 'B_big']
    ]
    .sum(axis=1)
)

print("\n")
print("=" * 60)
print("PROBABILITY CHECK")
print("=" * 60)

print(submission['prob_sum'].head())


# ============================================
# DROP CHECK COLUMN
# ============================================

submission = submission.drop(
    columns=['prob_sum']
)


# ============================================
# SAVE SUBMISSION
# ============================================

submission.to_csv(
    'submission.csv',
    index=False
)

print("\n")
print("=" * 60)
print("SUBMISSION FILE CREATED")
print("=" * 60)

print(submission.head())