# ============================================
# AIPL 2026 - FINAL WORKING PIPELINE
# LEAKAGE FREE + ELO + VALID SUBMISSION
# ============================================

# ============================================
# IMPORTS
# ============================================

import pandas as pd
import numpy as np

from sklearn.metrics import log_loss
from catboost import CatBoostClassifier


# ============================================
# LOAD TRAIN DATA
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

final_scores = (
    train_df.groupby(['Match ID', 'Innings'])
    .agg({
        'Innings Runs': 'max',
        'Innings Wickets': 'max'
    })
    .reset_index()
)

# FIRST INNINGS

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

# SECOND INNINGS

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
# TARGET CREATION
# ============================================

def create_target(row):

    winner = row['match_won_by']

    first_team = row['Bat First']

    first_runs = row['first_runs']
    second_runs = row['second_runs']

    run_margin = abs(first_runs - second_runs)

    wickets_left = 10 - row['second_wickets']

    # BAT FIRST TEAM WON

    if winner == first_team:

        if run_margin <= 20:
            return 'A_small'
        else:
            return 'A_big'

    # CHASING TEAM WON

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
# REMOVE LEAKAGE
# ============================================

match_df = match_df.drop(
    columns=[
        'first_runs',
        'second_runs',
        'second_wickets'
    ]
)


# ============================================
# RECENT FORM FEATURES
# ============================================

print("\n")
print("=" * 60)
print("CREATING RECENT FORM FEATURES")
print("=" * 60)

match_df['bat_first_win'] = (
    match_df['match_won_by'] ==
    match_df['Bat First']
).astype(int)

match_df['bat_second_win'] = (
    match_df['match_won_by'] ==
    match_df['Bat Second']
).astype(int)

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

match_df['bat_first_recent_win_rate'] = (
    match_df['bat_first_recent_win_rate']
    .fillna(0.5)
)

match_df['bat_second_recent_win_rate'] = (
    match_df['bat_second_recent_win_rate']
    .fillna(0.5)
)


# ============================================
# VENUE FEATURES
# ============================================

print("\n")
print("=" * 60)
print("CREATING VENUE FEATURES")
print("=" * 60)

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
    match_df['toss_decision'] == 'bat'
).astype(int)


# ============================================
# ELO FEATURES
# ============================================

print("\n")
print("=" * 60)
print("CREATING ELO FEATURES")
print("=" * 60)

INITIAL_ELO = 1500
K_FACTOR = 32

team_elo = {}

bat_first_elo_list = []
bat_second_elo_list = []
elo_diff_list = []

for idx, row in match_df.iterrows():

    team1 = row['Bat First']
    team2 = row['Bat Second']

    # INITIALIZE

    if team1 not in team_elo:
        team_elo[team1] = INITIAL_ELO

    if team2 not in team_elo:
        team_elo[team2] = INITIAL_ELO

    elo1 = team_elo[team1]
    elo2 = team_elo[team2]

    # SAVE PRE-MATCH ELO

    bat_first_elo_list.append(elo1)
    bat_second_elo_list.append(elo2)

    elo_diff_list.append(elo1 - elo2)

    # EXPECTED SCORE

    expected1 = 1 / (1 + 10 ** ((elo2 - elo1) / 400))
    expected2 = 1 - expected1

    # ACTUAL RESULT

    if row['match_won_by'] == team1:

        score1 = 1
        score2 = 0

    else:

        score1 = 0
        score2 = 1

    # UPDATE ELO

    new_elo1 = elo1 + K_FACTOR * (score1 - expected1)
    new_elo2 = elo2 + K_FACTOR * (score2 - expected2)

    team_elo[team1] = new_elo1
    team_elo[team2] = new_elo2


# SAVE ELO FEATURES

match_df['bat_first_elo'] = bat_first_elo_list
match_df['bat_second_elo'] = bat_second_elo_list
match_df['elo_difference'] = elo_diff_list


# ============================================
# HANDLE MISSING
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

    'Venue',
    'Bat First',
    'Bat Second',

    'toss_winner',
    'toss_decision',

    'city',
    'season',

    'bat_first_recent_win_rate',
    'bat_second_recent_win_rate',

    'venue_bat_first_win_rate',

    'toss_winner_is_bat_first',
    'choose_bat_first',

    'bat_first_elo',
    'bat_second_elo',
    'elo_difference'
]

X = match_df[feature_cols]
y = match_df['target']

print("Feature Shape:", X.shape)


# ============================================
# TRAIN VALID SPLIT
# ============================================

print("\n")
print("=" * 60)
print("TRAIN VALID SPLIT")
print("=" * 60)

split_index = int(len(match_df) * 0.8)

X_train = X.iloc[:split_index].copy()
X_valid = X.iloc[split_index:].copy()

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
# FIX TRAIN CATEGORICAL TYPES
# ============================================

for col in cat_features:

    X_train[col] = (
        X_train[col]
        .fillna("unknown")
        .astype(str)
    )

    X_valid[col] = (
        X_valid[col]
        .fillna("unknown")
        .astype(str)
    )


# ============================================
# TRAIN MODEL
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
# LOAD TEST DATA
# ============================================

print("\n")
print("=" * 60)
print("LOADING TEST DATA")
print("=" * 60)

public_df = pd.read_csv(
    "public_lb_matches.csv"
)

schedule_df = pd.read_csv(
    "schedule.csv"
)

# COMBINE BOTH

test_df = pd.concat(
    [public_df, schedule_df],
    ignore_index=True
)

print(test_df.shape)

print(test_df.head())

print("\n")
print("TEST COLUMNS")
print("=" * 60)
print(test_df.columns.tolist())


# ============================================
# CREATE TEST FEATURES
# ============================================

test_features = pd.DataFrame()

test_features['Venue'] = test_df['venue']
test_features['city'] = test_df['city']

test_features['Bat First'] = test_df['team_a']
test_features['Bat Second'] = test_df['team_b']

# HANDLE TOSS

test_features['toss_winner'] = (
    test_df['toss_winner']
    .fillna(test_df['team_a'])
)

test_features['toss_decision'] = (
    test_df['toss_decision']
    .fillna('bat')
)

test_features['season'] = '2026'


# ============================================
# GLOBAL FEATURES
# ============================================

test_features['bat_first_recent_win_rate'] = (
    match_df['bat_first_recent_win_rate']
    .mean()
)

test_features['bat_second_recent_win_rate'] = (
    match_df['bat_second_recent_win_rate']
    .mean()
)

test_features['venue_bat_first_win_rate'] = (
    match_df['venue_bat_first_win_rate']
    .mean()
)

# TOSS FEATURES

test_features['toss_winner_is_bat_first'] = (
    test_features['toss_winner'] ==
    test_features['Bat First']
).astype(int)

test_features['choose_bat_first'] = (
    test_features['toss_decision'] == 'bat'
).astype(int)


# ============================================
# TEAM ELO FUNCTION
# ============================================

def get_team_elo(team):

    if team in team_elo:
        return team_elo[team]

    return INITIAL_ELO


# ============================================
# TEST ELO FEATURES
# ============================================

test_features['bat_first_elo'] = (
    test_features['Bat First']
    .apply(get_team_elo)
)

test_features['bat_second_elo'] = (
    test_features['Bat Second']
    .apply(get_team_elo)
)

test_features['elo_difference'] = (
    test_features['bat_first_elo'] -
    test_features['bat_second_elo']
)


# ============================================
# MATCH TRAIN FEATURE ORDER
# ============================================

test_features = test_features[
    feature_cols
]


# ============================================
# FIX TEST CATEGORICAL TYPES
# ============================================

for col in cat_features:

    test_features[col] = (
        test_features[col]
        .fillna("unknown")
        .astype(str)
    )


# ============================================
# FINAL PREDICTIONS
# ============================================

final_probs = model.predict_proba(
    test_features
)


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
# PROBABILITY CHECK
# ============================================

submission['prob_sum'] = (
    submission[
        [
            'A_small',
            'A_big',
            'B_small',
            'B_big'
        ]
    ]
    .sum(axis=1)
)

print("\n")
print("=" * 60)
print("PROBABILITY CHECK")
print("=" * 60)

print(submission['prob_sum'].head())


# ============================================
# REMOVE TEMP COLUMN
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
print("SUBMISSION CREATED")
print("=" * 60)

print(submission.head())

print("\n")
print("TOTAL SUBMISSION ROWS:")
print(len(submission))


# ============================================
# PIPELINE COMPLETE
# ============================================

print("\n")
print("=" * 60)
print("PIPELINE COMPLETED SUCCESSFULLY")
print("=" * 60)