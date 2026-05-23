# ============================================
# AIPL 2026 - FINAL PUSH VERSION
# WITH TEMPERATURE SMOOTHING
# ============================================

# BEST COMPONENTS:
# --------------------------------------------
# 1. Binary winner prediction
# 2. ELO ratings
# 3. Venue blowout tendency
# 4. Dynamic margin allocation
# 5. Temperature smoothing
#
# CURRENT BEST LB:
# 1.33800
# ============================================


# ============================================
# IMPORTS
# ============================================

import pandas as pd
import numpy as np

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


# ============================================
# MATCH LEVEL DATASET
# ============================================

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

match_df['Date'] = pd.to_datetime(
    match_df['Date']
)

match_df = match_df.sort_values(
    'Date'
).reset_index(drop=True)

print(match_df.shape)


# ============================================
# TARGET CREATION
# ============================================

final_scores = (
    train_df.groupby(['Match ID', 'Innings'])
    .agg({
        'Innings Runs': 'max',
        'Innings Wickets': 'max'
    })
    .reset_index()
)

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
# CREATE TARGETS
# ============================================

def create_target(row):

    winner = row['match_won_by']

    first_team = row['Bat First']

    first_runs = row['first_runs']
    second_runs = row['second_runs']

    run_margin = abs(first_runs - second_runs)

    wickets_left = 10 - row['second_wickets']

    if winner == first_team:

        if run_margin <= 20:
            return 'A_small'
        else:
            return 'A_big'

    else:

        if wickets_left <= 5:
            return 'B_small'
        else:
            return 'B_big'


match_df['target_4class'] = match_df.apply(
    create_target,
    axis=1
)

match_df['target_binary'] = (
    match_df['match_won_by'] ==
    match_df['Bat First']
).astype(int)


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
# BASIC WIN FLAGS
# ============================================

match_df['bat_first_win'] = (
    match_df['match_won_by'] ==
    match_df['Bat First']
).astype(int)

match_df['bat_second_win'] = (
    match_df['match_won_by'] ==
    match_df['Bat Second']
).astype(int)


# ============================================
# RECENT FORM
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

match_df['venue_chasing_bias'] = (
    1 -
    match_df['venue_bat_first_win_rate']
)


# ============================================
# VENUE BIG WIN BIAS
# ============================================

match_df['is_big_win'] = (
    match_df['target_4class']
    .isin(['A_big', 'B_big'])
).astype(int)

venue_margin_stats = (
    match_df.groupby('Venue')['is_big_win']
    .mean()
    .reset_index()
)

venue_margin_stats.columns = [
    'Venue',
    'venue_big_win_rate'
]

match_df = match_df.merge(
    venue_margin_stats,
    on='Venue',
    how='left'
)


# ============================================
# TOSS FEATURES
# ============================================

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

INITIAL_ELO = 1500
K_FACTOR = 24

team_elo = {}

bat_first_elo_list = []
bat_second_elo_list = []
elo_diff_list = []

for idx, row in match_df.iterrows():

    team1 = row['Bat First']
    team2 = row['Bat Second']

    if team1 not in team_elo:
        team_elo[team1] = INITIAL_ELO

    if team2 not in team_elo:
        team_elo[team2] = INITIAL_ELO

    elo1 = team_elo[team1]
    elo2 = team_elo[team2]

    bat_first_elo_list.append(elo1)
    bat_second_elo_list.append(elo2)

    elo_diff_list.append(elo1 - elo2)

    expected1 = 1 / (1 + 10 ** ((elo2 - elo1) / 400))
    expected2 = 1 - expected1

    if row['match_won_by'] == team1:

        score1 = 1
        score2 = 0

    else:

        score1 = 0
        score2 = 1

    new_elo1 = elo1 + K_FACTOR * (score1 - expected1)
    new_elo2 = elo2 + K_FACTOR * (score2 - expected2)

    team_elo[team1] = new_elo1
    team_elo[team2] = new_elo2

match_df['bat_first_elo'] = bat_first_elo_list
match_df['bat_second_elo'] = bat_second_elo_list

match_df['elo_difference'] = elo_diff_list

match_df['strength_ratio'] = (
    match_df['bat_first_elo'] /
    match_df['bat_second_elo']
)

match_df['elo_gap_abs'] = (
    abs(match_df['elo_difference'])
)


# ============================================
# FEATURE SET
# ============================================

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
    'venue_chasing_bias',

    'venue_big_win_rate',

    'toss_winner_is_bat_first',
    'choose_bat_first',

    'bat_first_elo',
    'bat_second_elo',

    'elo_difference',
    'strength_ratio',
    'elo_gap_abs'
]

X = match_df[feature_cols]

y = match_df['target_binary']


# ============================================
# TEMPORAL SPLIT
# ============================================

validation_size = 220

split_index = len(match_df) - validation_size

X_train = X.iloc[:split_index].copy()
X_valid = X.iloc[split_index:].copy()

y_train = y.iloc[:split_index]
y_valid = y.iloc[split_index:]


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
# FIX TYPES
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
print("TRAINING MODEL")
print("=" * 60)

model = CatBoostClassifier(

    iterations=250,

    learning_rate=0.03,

    depth=5,

    l2_leaf_reg=8,

    loss_function='Logloss',

    eval_metric='Logloss',

    verbose=50,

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
# LOAD TEST DATA
# ============================================

public_df = pd.read_csv(
    "public_lb_matches.csv"
)

schedule_df = pd.read_csv(
    "schedule.csv"
)

test_df = pd.concat(
    [public_df, schedule_df],
    ignore_index=True
)

print("\n")
print("=" * 60)
print("TEST SHAPE")
print("=" * 60)

print(test_df.shape)


# ============================================
# LOOKUPS
# ============================================

latest_team_form = {}

for team in match_df['Bat First'].unique():

    temp = match_df[
        match_df['Bat First'] == team
    ]

    latest_team_form[team] = (
        temp['bat_first_recent_win_rate']
        .iloc[-1]
    )


def get_team_elo(team):

    if team in team_elo:
        return team_elo[team]

    return INITIAL_ELO


venue_big_win_lookup = {}

for _, row in venue_margin_stats.iterrows():

    venue_big_win_lookup[
        row['Venue']
    ] = row['venue_big_win_rate']


# ============================================
# CREATE TEST FEATURES
# ============================================

test_features = pd.DataFrame()

test_features['Venue'] = test_df['venue']
test_features['city'] = test_df['city']

test_features['Bat First'] = test_df['team_a']
test_features['Bat Second'] = test_df['team_b']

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
# TEAM FEATURES
# ============================================

test_features['bat_first_recent_win_rate'] = (
    test_features['Bat First']
    .map(latest_team_form)
    .fillna(0.5)
)

test_features['bat_second_recent_win_rate'] = (
    test_features['Bat Second']
    .map(latest_team_form)
    .fillna(0.5)
)

test_features['venue_bat_first_win_rate'] = (
    match_df['venue_bat_first_win_rate']
    .mean()
)

test_features['venue_chasing_bias'] = (
    1 -
    test_features['venue_bat_first_win_rate']
)

test_features['venue_big_win_rate'] = (
    test_features['Venue']
    .map(venue_big_win_lookup)
    .fillna(0.5)
)


# ============================================
# TOSS FEATURES
# ============================================

test_features['toss_winner_is_bat_first'] = (
    test_features['toss_winner'] ==
    test_features['Bat First']
).astype(int)

test_features['choose_bat_first'] = (
    test_features['toss_decision'] == 'bat'
).astype(int)


# ============================================
# ELO FEATURES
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

test_features['strength_ratio'] = (
    test_features['bat_first_elo'] /
    test_features['bat_second_elo']
)

test_features['elo_gap_abs'] = (
    abs(test_features['elo_difference'])
)


# ============================================
# FINAL ORDER
# ============================================

test_features = test_features[
    feature_cols
]


# ============================================
# FIX TEST TYPES
# ============================================

for col in cat_features:

    test_features[col] = (
        test_features[col]
        .fillna("unknown")
        .astype(str)
    )


# ============================================
# BINARY PREDICTIONS
# ============================================

binary_probs = model.predict_proba(
    test_features
)

P_A = binary_probs[:, 1]
P_B = binary_probs[:, 0]


# ============================================
# DYNAMIC MARGIN ALLOCATION
# ============================================

elo_gap = test_features['elo_gap_abs'].values

normalized_gap = (
    elo_gap /
    (elo_gap.max() + 1e-6)
)

venue_big_bias = (
    test_features['venue_big_win_rate']
    .values
)

dynamic_big_factor = (
    0.48 +
    0.22 * normalized_gap +
    0.10 * (venue_big_bias - 0.5)
)

dynamic_big_factor = np.clip(
    dynamic_big_factor,
    0.35,
    0.80
)

dynamic_small_factor = (
    1 -
    dynamic_big_factor
)


# ============================================
# FINAL CLASS PROBABILITIES
# ============================================

A_big = P_A * dynamic_big_factor
A_small = P_A * dynamic_small_factor

B_big = P_B * dynamic_big_factor
B_small = P_B * dynamic_small_factor


# ============================================
# CREATE SUBMISSION
# ============================================

submission = pd.DataFrame({

    'match_id': test_df['match_id'],

    'A_small': A_small,
    'A_big': A_big,

    'B_small': B_small,
    'B_big': B_big
})


# ============================================
# NORMALIZE
# ============================================

prob_cols = [
    'A_small',
    'A_big',
    'B_small',
    'B_big'
]

submission[prob_cols] = (
    submission[prob_cols]
    .div(
        submission[prob_cols]
        .sum(axis=1),
        axis=0
    )
)


# ============================================
# TEMPERATURE SMOOTHING
# ============================================

# Slightly soften probabilities
# Helps log-loss robustness

temperature = 0.97

submission[prob_cols] = (
    submission[prob_cols] ** temperature
)

submission[prob_cols] = (
    submission[prob_cols]
    .div(
        submission[prob_cols]
        .sum(axis=1),
        axis=0
    )
)


# ============================================
# FINAL CHECK
# ============================================

submission['prob_sum'] = (
    submission[prob_cols]
    .sum(axis=1)
)

print("\n")
print("=" * 60)
print("PROBABILITY CHECK")
print("=" * 60)

print(submission['prob_sum'].head())


# ============================================
# REMOVE TEMP
# ============================================

submission = submission.drop(
    columns=['prob_sum']
)


# ============================================
# SAVE
# ============================================

submission.to_csv(
    'submission_final_push.csv',
    index=False
)

print("\n")
print("=" * 60)
print("FINAL SUBMISSION CREATED")
print("=" * 60)

print(submission.head())

print("\nTOTAL ROWS:", len(submission))