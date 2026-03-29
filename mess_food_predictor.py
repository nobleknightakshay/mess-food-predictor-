# Mess Food Quality Predictor
# BYOP Project - Fundamentals of AI and ML
#
# I built this project because I live in a hostel and genuinely got tired
# of not knowing whether the mess food was going to be decent or terrible
# on any given day. I figured if I could find patterns in what makes mess
# food good or bad, maybe it could actually help someone fix it.
#
# The idea is simple - collect meal data, run some ML models, and see
# what actually drives student satisfaction with hostel food.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (10, 6)
sns.set_theme(style="whitegrid")

print("Mess Food Quality Predictor")
print("BYOP Project - Fundamentals of AI and ML")
print("------------------------------------------")


# Step 1 - Creating the dataset
#
# I could not collect real data from my hostel in time for submission,
# so I generated a synthetic dataset that mirrors realistic mess patterns.
# For example, Sunday meals tend to be rated higher, longer waiting times
# lead to worse experiences, and hygiene clearly affects how food is perceived.
# This is a common and accepted approach when real data is unavailable.

print("\nStep 1: Generating the hostel mess dataset")

np.random.seed(42)
n_samples = 500

days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
meal_types = ['Breakfast', 'Lunch', 'Dinner']
menu_types = ['South Indian', 'North Indian', 'Rice-based', 'Snacks', 'Continental']

data = {
    'day_of_week': np.random.choice(days, n_samples),
    'meal_type': np.random.choice(meal_types, n_samples),
    'menu_item_type': np.random.choice(menu_types, n_samples),
    'is_special_day': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
    'waiting_time_mins': np.random.randint(2, 30, n_samples),
    'quantity_sufficient': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
    'hygiene_rating': np.random.randint(1, 6, n_samples),
    'serving_temp_ok': np.random.choice([0, 1], n_samples, p=[0.25, 0.75]),
    'variety_score': np.random.randint(1, 6, n_samples),
}

df = pd.DataFrame(data)

# The taste rating is calculated using a weighted combination of the features.
# I put more weight on hygiene and variety because from experience those matter most.
# Waiting time has a negative effect and special day meals get a bonus.
# Some random noise is added to keep it realistic.

taste = (
    df['hygiene_rating'] * 0.5
    + df['variety_score'] * 0.4
    + df['quantity_sufficient'] * 0.6
    + df['serving_temp_ok'] * 0.5
    + df['is_special_day'] * 0.8
    - df['waiting_time_mins'] * 0.03
    + np.where(df['menu_item_type'] == 'South Indian', 0.4, 0)
    + np.where(df['menu_item_type'] == 'North Indian', 0.3, 0)
    + np.where(df['meal_type'] == 'Dinner', 0.2, 0)
    + np.where(df['day_of_week'] == 'Sunday', 0.6, 0)
    + np.random.normal(0, 0.3, n_samples)
)

df['taste_rating'] = np.clip(taste, 1, 5).round(1)

df.to_csv('mess_food_dataset.csv', index=False)
print("Dataset ready with", n_samples, "records and", df.shape[1], "features")
print("Saved as mess_food_dataset.csv")


# Step 2 - Exploratory Data Analysis
#
# Before training any model I wanted to understand the data visually.
# I looked at how ratings are distributed, how different meal types compare,
# how the day of the week affects satisfaction, and whether hygiene
# actually correlates with taste the way I suspected it would.

print("\nStep 2: Exploratory Data Analysis")
print("\nDataset summary:")
print(df.describe())

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Mess Food Quality - Exploratory Data Analysis', fontsize=16, fontweight='bold')

axes[0, 0].hist(df['taste_rating'], bins=20, color='steelblue', edgecolor='white')
axes[0, 0].set_title('Distribution of Taste Ratings')
axes[0, 0].set_xlabel('Taste Rating (1 to 5)')
axes[0, 0].set_ylabel('Number of Records')

meal_avg = df.groupby('meal_type')['taste_rating'].mean().sort_values(ascending=False)
axes[0, 1].bar(meal_avg.index, meal_avg.values, color=['#2ecc71', '#3498db', '#e74c3c'])
axes[0, 1].set_title('Average Taste Rating by Meal Type')
axes[0, 1].set_xlabel('Meal Type')
axes[0, 1].set_ylabel('Average Rating')
axes[0, 1].set_ylim(0, 5)

day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
day_avg = df.groupby('day_of_week')['taste_rating'].mean().reindex(day_order)
axes[1, 0].plot(day_avg.index, day_avg.values, marker='o', color='purple', linewidth=2, markersize=8)
axes[1, 0].set_title('Average Taste Rating Across the Week')
axes[1, 0].set_xlabel('Day of the Week')
axes[1, 0].set_ylabel('Average Rating')
axes[1, 0].tick_params(axis='x', rotation=30)

axes[1, 1].scatter(df['hygiene_rating'], df['taste_rating'], alpha=0.4, color='tomato')
axes[1, 1].set_title('Hygiene Rating vs Taste Rating')
axes[1, 1].set_xlabel('Hygiene Rating')
axes[1, 1].set_ylabel('Taste Rating')

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight')
plt.close()
print("EDA plots saved as eda_plots.png")


# Step 3 - Preprocessing
#
# Since the models only understand numbers, I had to convert the categorical
# columns like day of week, meal type, and menu type into numerical values
# using Label Encoding. I also scaled all features using Standard Scaler
# so that no single feature dominates just because of its range.

print("\nStep 3: Preprocessing the data")

df_model = df.copy()
le = LabelEncoder()
for col in ['day_of_week', 'meal_type', 'menu_item_type']:
    df_model[col] = le.fit_transform(df_model[col])

X = df_model.drop('taste_rating', axis=1)
y = df_model['taste_rating']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
print("Training records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])


# Step 4 - Training the models
#
# I trained two models to compare their performance.
# Linear Regression is the simpler baseline model.
# Random Forest is an ensemble of decision trees that can capture
# more complex relationships in the data.
# I also wanted to get feature importances from Random Forest to see
# which factors actually matter most in predicting food satisfaction.

print("\nStep 4: Training the models")

lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)

lr_rmse = np.sqrt(mean_squared_error(y_test, lr_preds))
lr_mae  = mean_absolute_error(y_test, lr_preds)
lr_r2   = r2_score(y_test, lr_preds)

print("\nLinear Regression results:")
print("  RMSE:", round(lr_rmse, 4))
print("  MAE :", round(lr_mae, 4))
print("  R2  :", round(lr_r2, 4))

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))
rf_mae  = mean_absolute_error(y_test, rf_preds)
rf_r2   = r2_score(y_test, rf_preds)

print("\nRandom Forest results:")
print("  RMSE:", round(rf_rmse, 4))
print("  MAE :", round(rf_mae, 4))
print("  R2  :", round(rf_r2, 4))


# Step 5 - Visualising the results

print("\nStep 5: Generating result plots")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Model Results - Mess Food Quality Predictor', fontsize=15, fontweight='bold')

axes[0].scatter(y_test, lr_preds, alpha=0.5, color='steelblue')
axes[0].plot([1, 5], [1, 5], 'r--', linewidth=2)
axes[0].set_title('Linear Regression\nActual vs Predicted')
axes[0].set_xlabel('Actual Rating')
axes[0].set_ylabel('Predicted Rating')

axes[1].scatter(y_test, rf_preds, alpha=0.5, color='green')
axes[1].plot([1, 5], [1, 5], 'r--', linewidth=2)
axes[1].set_title('Random Forest\nActual vs Predicted')
axes[1].set_xlabel('Actual Rating')
axes[1].set_ylabel('Predicted Rating')

feature_names = X.columns.tolist()
importances = rf.feature_importances_
sorted_idx = np.argsort(importances)
axes[2].barh([feature_names[i] for i in sorted_idx], importances[sorted_idx], color='coral')
axes[2].set_title('Feature Importance\nfrom Random Forest')
axes[2].set_xlabel('Importance Score')

plt.tight_layout()
plt.savefig('model_results.png', dpi=150, bbox_inches='tight')
plt.close()
print("Result plots saved as model_results.png")


# Step 6 - Final summary

print("\n------------------------------------------")
print("Final Results Summary")
print("------------------------------------------")
print(f"\n{'Model':<25} {'RMSE':<10} {'MAE':<10} {'R2':<10}")
print(f"{'Linear Regression':<25} {lr_rmse:<10.4f} {lr_mae:<10.4f} {lr_r2:<10.4f}")
print(f"{'Random Forest':<25} {rf_rmse:<10.4f} {rf_mae:<10.4f} {rf_r2:<10.4f}")

print("\nTop features that influence taste rating:")
feat_imp = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
for name, imp in feat_imp[:4]:
    print(f"  {name:<25} {imp:.4f}")

print("\nFiles generated by this script:")
print("  mess_food_dataset.csv")
print("  eda_plots.png")
print("  model_results.png")

print("\nProject complete.")
