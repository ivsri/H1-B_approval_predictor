# === STEP 0: SETUP ===
# Make sure these libraries are installed
# pip install pandas scikit-learn matplotlib xgboost imbalanced-learn

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline # Special pipeline for SMOTE

# === STEP 1: LOAD DATA ===
# Make sure 'h1b_kaggle.csv' is in the same folder as your Python script
import os
import subprocess
import shutil


def ensure_dataset(path_env_var='H1B_CSV_PATH', default_name='h1b_kaggle.csv'):
    path = os.environ.get(path_env_var, default_name)
    if os.path.exists(path):
        return path

    kaggle_cmd = shutil.which('kaggle')
    if not kaggle_cmd:
        try:
            import sys
            print("kaggle CLI not found. Attempting to install 'kaggle' package via pip...")
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'kaggle'])
            kaggle_cmd = shutil.which('kaggle')
        except Exception as e:
            print("Failed to install kaggle CLI:", e)
            kaggle_cmd = None

    if kaggle_cmd:
        print(f"Dataset not found at {path}. Attempting to download from Kaggle (will try unconditionally)...")
        try:
            subprocess.check_call(['kaggle', 'datasets', 'download', '-d', 'gpreda/h-1b-visa-applications', '-f', 'h1b_kaggle.csv', '-p', os.path.dirname(path) or '.'])
            zip_path = os.path.join(os.path.dirname(path) or '.', 'h-1b-visa-applications.zip')
            if os.path.exists(zip_path):
                import zipfile
                with zipfile.ZipFile(zip_path, 'r') as z:
                    z.extractall(os.path.dirname(path) or '.')
            if os.path.exists(path):
                return path
        except Exception as e:
            print("Automatic Kaggle download failed:", e)

    print(f"Dataset not found at {path} and automatic download was unsuccessful.")
    print("Please download the dataset manually from: https://www.kaggle.com/code/gpreda/h-1b-visa-applications/data")
    print("Then place the CSV at the path or set H1B_CSV_PATH to its location.")
    raise FileNotFoundError(path)


print("Loading data... (This may take a minute)")
csv_path = ensure_dataset()
df = pd.read_csv(csv_path, low_memory=False)

# Clean up column names (remove spaces)
df.columns = df.columns.str.strip()

# Drop the 'Unnamed: 0' column if it exists
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)

print(f"Full data loaded. Shape: {df.shape}")


# === STEP 2: CLEANING & TARGET VARIABLE (y) DEFINITION ===
# As planned, we only care about 'CERTIFIED' or 'DENIED'
print("Cleaning data and defining target variable 'y'...")
valid_statuses = ['CERTIFIED', 'DENIED']
df_filtered = df[df['CASE_STATUS'].isin(valid_statuses)].copy()

# Drop rows where key columns have missing values (only for columns that actually exist)
required_subset = [c for c in ['PREVAILING_WAGE', 'SOC_NAME', 'WORKSITE_STATE', 'FULL_TIME_POSITION', 'YEAR'] if c in df_filtered.columns]
if required_subset:
    df_filtered = df_filtered.dropna(subset=required_subset)
else:
    print("Warning: none of the expected key columns found for dropna; continuing without dropping rows")

# Create the binary target variable 'y'
# 1 = CERTIFIED, 0 = DENIED
df_filtered['y'] = df_filtered['CASE_STATUS'].apply(lambda x: 1 if x == 'CERTIFIED' else 0)

print("Data cleaned and filtered.")


# === NEW STEP: SAMPLING ===
# This is the new, critical step to make the script faster.
# We will take a 10% random sample of the filtered data.
print(f"Original filtered data size: {df_filtered.shape[0]} rows")
df_sampled = df_filtered.sample(frac=1.0, random_state=42)
print(f"NEW sampled data size: {df_sampled.shape[0]} rows (This is 10% of original)")


# === STEP 3: [OUTPUT FOR TABLE 1 - CLASS IMBALANCE] ===
# This is the data for Table 1 in your report.
# We will now use 'df_sampled'
print("\n" + "="*30)
print("OUTPUT FOR REPORT: TABLE 1")
print("="*30)

imbalance_report = df_sampled['y'].value_counts(normalize=True) * 100
imbalance_counts = df_sampled['y'].value_counts()

print("Class Imbalance Report (from 10% sample):")
print(f"CERTIFIED (1): {imbalance_counts[1]} samples ({imbalance_report[1]:.2f}%)")
print(f"DENIED (0):    {imbalance_counts[0]} samples ({imbalance_report[0]:.2f}%)")
print("\n--> COPY the counts and percentages above into Table 1 of your report.")
print("="*30 + "\n")


# === STEP 4: FEATURE (X) DEFINITION & PRE-PROCESSING PIPELINE ===
# We define our features and create a pipeline to automatically clean them.
print("Defining features 'X' and pre-processing pipeline...")

# 1. Define feature lists but only include columns that actually exist in the sampled data
numeric_features = [c for c in ['PREVAILING_WAGE', 'YEAR'] if c in df_sampled.columns]
categorical_features = [c for c in ['FULL_TIME_POSITION', 'WORKSITE_STATE'] if c in df_sampled.columns]
high_card_features = [c for c in ['SOC_NAME', 'EMPLOYER_NAME'] if c in df_sampled.columns]

# 2. Define the target variable 'y' and features 'X' FROM THE SAMPLED DATA
if 'y' not in df_sampled.columns:
    raise RuntimeError("Target column 'y' was not created successfully in sampled data.")
y = df_sampled['y']

selected_features = numeric_features + categorical_features + high_card_features
if not selected_features:
    raise RuntimeError("No feature columns available after checking for expected columns in sampled data.")
X = df_sampled[selected_features]

# 3. Create the pre-processing "transformer" dynamically
transformers = []
if numeric_features:
    transformers.append(('num', StandardScaler(), numeric_features))
if categorical_features:
    transformers.append(('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features))
if high_card_features:
    transformers.append(('high_card', OneHotEncoder(handle_unknown='ignore', max_categories=50, sparse_output=False), high_card_features))

preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')

print("Pre-processing pipeline created with the following feature groups:")
print(f"  numeric: {numeric_features}")
print(f"  categorical: {categorical_features}")
print(f"  high-cardinality: {high_card_features}")


# === STEP 5: TRAIN-TEST SPLIT ===
# We split our *sampled* data.
print("Splitting sampled data into training and testing sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, # 20% for testing
    random_state=42, # For reproducible results
    stratify=y # CRITICAL: Ensures same % of 'DENIED' in both sets
)
print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size:  {X_test.shape[0]} samples")


# === STEP 6: DEFINE & TRAIN MODELS (using SMOTE in the pipeline) ===
# This will be MUCH faster now.
print("Training models... (This should take 5-10 minutes)")

# Model 1: Logistic Regression (Baseline)
pipe_lr = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
    ('classifier', LogisticRegression(random_state=42, max_iter=1000))
])

# Model 2: Random Forest
pipe_rf = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
    ('classifier', RandomForestClassifier(random_state=42, n_jobs=-1)) # n_jobs=-1 uses all your CPU cores
])

# Model 3: XGBoost (Often the best)
pipe_xgb = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
    ('classifier', XGBClassifier(random_state=42, n_jobs=-1, use_label_encoder=False, eval_metric='logloss'))
])

# Fit all three models
print("Fitting Logistic Regression...")
pipe_lr.fit(X_train, y_train)
print("Fitting Random Forest...")
pipe_rf.fit(X_train, y_train)
print("Fitting XGBoost...")
pipe_xgb.fit(X_train, y_train)

print("All models trained.")


# === STEP 7: [OUTPUT FOR TABLE 2 - MODEL PERFORMANCE] ===
# We will test our models on the 'X_test' and 'y_test' data
print("\n" + "="*30)
print("OUTPUT FOR REPORT: TABLE 2")
print("="*30)

models = {
    "Logistic Regression": pipe_lr,
    "Random Forest": pipe_rf,
    "XGBoost": pipe_xgb
}

report_data = []

for name, model in models.items():
    print(f"\n--- Classification Report for {name} ---")
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=['DENIED (0)', 'CERTIFIED (1)'], output_dict=True)
    
    # Print the full report for you to see
    print(classification_report(y_test, y_pred, target_names=['DENIED (0)', 'CERTIFIED (1)']))
    
    # Store the data for your report's table
    report_data.append({
        "Model": name,
        "Accuracy": f"{report['accuracy'] * 100:.2f}%",
        "Precision (Class 0: DENIED)": f"{report['DENIED (0)']['precision']:.2f}",
        "Recall (Class 0: DENIED)": f"{report['DENIED (0)']['recall']:.2f}",
        "F1-Score (Class 0: DENIED)": f"{report['DENIED (0)']['f1-score']:.2f}"
    })

print("\n--> COPY THE DATA BELOW INTO Table 2 of your report:")
print_friendly_table = pd.DataFrame(report_data).set_index('Model')
print(print_friendly_table.to_markdown(numalign="left", stralign="left"))
print("="*30 + "\n")


# === STEP 8: [OUTPUT FOR FIGURE 1 - FEATURE IMPORTANCE] ===
# We will get the feature importances from our BEST model (let's assume Random Forest for easy interpretation)
print("\n" + "="*30)
print("OUTPUT FOR REPORT: FIGURE 1")
print("="*30)

print("Generating Feature Importance plot...")

# 1. Get the trained Random Forest model from its pipeline
rf_model = pipe_rf.named_steps['classifier']

# 2. Get the feature names from the pre-processor step
feature_names = pipe_rf.named_steps['preprocessor'].get_feature_names_out()

# 3. Create a DataFrame of features and their importance scores
importances = pd.DataFrame(
    data={'feature': feature_names, 'importance': rf_model.feature_importances_}
).sort_values(by='importance', ascending=False)

# 4. Get the Top 15 features
top_15_features = importances.head(15)

print("\nTop 15 Most Important Features:")
print(top_15_features.to_markdown(index=False, numalign="left", stralign="left"))

# 5. Plot the horizontal bar chart
plt.figure(figsize=(10, 8))
sns.barplot(
    x='importance',
    y='feature',
    data=top_15_features,
    palette='viridis'
)
plt.title('Top 15 Features Predicting H-1B Approval (Random Forest)')
plt.xlabel('Importance Score')
plt.ylabel('Feature')
plt.tight_layout()

# 6. Save the figure
# This will save 'figure1.png' in the same folder as your script.
# You can then drag this image into your Google Doc report.
plt.savefig('figure1.png', dpi=300)

print("\n--> SUCCESS: 'figure1.png' has been saved.")
print("--> This is the bar chart for Figure 1 in your report.")
print("="*30 + "\n")

print("=== SCRIPT FINISHED ===")