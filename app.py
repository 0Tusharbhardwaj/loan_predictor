import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.feature_selection import VarianceThreshold
import os

st.set_page_config(page_title="Interactive ML Pipeline", layout="wide", page_icon="⚙️")

# --- INITIALIZE SESSION STATE ---
if 'df' not in st.session_state:
    st.session_state.df = None
if 'target_col' not in st.session_state:
    st.session_state.target_col = None
if 'df_cleaned' not in st.session_state:
    st.session_state.df_cleaned = None
if 'features' not in st.session_state:
    st.session_state.features = None
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'model' not in st.session_state:
    st.session_state.model = None
if 'model_name' not in st.session_state:
    st.session_state.model_name = "Logistic Regression"
if 'encoders' not in st.session_state:
    st.session_state.encoders = {}

# --- HELPER FUNCTIONS ---
def encode_categorical(df):
    encoders = {}
    df_enc = df.copy()
    for col in df_enc.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        # Drop NaNs before fitting or fill them with a placeholder
        df_enc[col] = df_enc[col].astype(str)
        df_enc[col] = le.fit_transform(df_enc[col])
        encoders[col] = le
    return df_enc, encoders

# --- PIPELINE STEPS ---

def reset_pipeline():
    st.session_state.df_cleaned = None
    st.session_state.features = None
    st.session_state.X_train = None
    st.session_state.model = None
    st.session_state.encoders = {}
    st.session_state.target_col = None

def step_1_input():
    st.header("1. Input Data")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Upload Dataset")
        uploaded_file = st.file_uploader("Upload CSV", type="csv")
        
    with col2:
        st.subheader("OR Auto-Load")
        if st.button("Load 'Loan Prediction.csv'"):
            if os.path.exists("Loan Prediction.csv"):
                st.session_state.df = pd.read_csv("Loan Prediction.csv")
                reset_pipeline()
                st.success("Successfully loaded Loan Prediction.csv")
            else:
                st.error("File not found! Please upload manually.")

    if uploaded_file is not None:
        # Check if it's a new file to avoid constant resetting
        if 'last_uploaded' not in st.session_state or st.session_state.last_uploaded != uploaded_file.name:
            st.session_state.df = pd.read_csv(uploaded_file)
            st.session_state.last_uploaded = uploaded_file.name
            reset_pipeline()
            st.success("Successfully uploaded file!")

    if st.session_state.df is not None:
        df = st.session_state.df
        st.write(f"**Dataset Shape:** {df.shape[0]} rows, {df.shape[1]} columns")
        
        # Sampling option to prevent freezing
        if df.shape[0] > 10000:
            st.warning("⚠️ Large dataset detected! Processing may be slow. Consider sampling.")
            sample_size = st.number_input("Sample Dataset (Rows)", min_value=1000, value=10000, max_value=df.shape[0], step=1000)
            if st.button("Apply Sample"):
                st.session_state.df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
                st.success(f"Sampled down to {sample_size} rows.")
                st.rerun()

        st.write("**Dataset Preview:**")
        st.dataframe(df.head())

        cols = df.columns.tolist()
        # Suggest target
        default_target = "Risk_Flag" if "Risk_Flag" in cols else cols[-1]
        target = st.selectbox("Select Target Variable", cols, index=cols.index(default_target) if default_target in cols else 0)
        st.session_state.target_col = target

        st.subheader("PCA Visualization (2D)")
        if st.button("Generate PCA Plot"):
            with st.spinner("Calculating PCA..."):
                df_drop_na = df.dropna()
                X_pca, _ = encode_categorical(df_drop_na.drop(columns=[target]))
                X_pca = StandardScaler().fit_transform(X_pca)
                
                pca = PCA(n_components=2)
                components = pca.fit_transform(X_pca)
                
                fig = px.scatter(
                    components, x=0, y=1, color=df_drop_na[target].astype(str),
                    title="2D PCA of Dataset", labels={'0': 'PC 1', '1': 'PC 2', 'color': target}
                )
                st.plotly_chart(fig, use_container_width=True)

def step_2_eda():
    st.header("2. Exploratory Data Analysis (EDA)")
    if st.session_state.df is None:
        st.warning("Please load data in Step 1 first.")
        return
    
    df = st.session_state.df
    target = st.session_state.target_col
    
    if target not in df.columns:
        st.error(f"Target column '{target}' not found in dataset. Please go back to Step 1 and re-select the target.")
        return

    st.subheader("Summary Statistics")
    st.dataframe(df.describe())

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Target Variable Distribution")
        fig = px.histogram(df, x=target, color=target, text_auto=True, title=f"Distribution of {target}")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Missing Values")
        missing_df = pd.DataFrame(df.isnull().sum(), columns=['Missing Count'])
        missing_df = missing_df[missing_df['Missing Count'] > 0]
        if missing_df.empty:
            st.success("No missing values found!")
        else:
            fig = px.bar(missing_df, y='Missing Count', title="Missing Values per Column")
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Correlation Heatmap")
    df_enc, _ = encode_categorical(df)
    plt.figure(figsize=(12, 8))
    sns.heatmap(df_enc.corr(), annot=False, cmap='coolwarm')
    st.pyplot(plt)

    st.subheader("Interactive Feature Explorer")
    feature = st.selectbox("Select Feature to plot against Target", df.columns)
    if pd.api.types.is_numeric_dtype(df[feature]):
        fig = px.box(df, x=target, y=feature, color=target)
        st.plotly_chart(fig, use_container_width=True)
    else:
        fig = px.histogram(df, x=feature, color=target, barmode='group')
        st.plotly_chart(fig, use_container_width=True)


def step_3_cleaning():
    st.header("3. Data Engineering & Cleaning")
    if st.session_state.df is None:
        st.warning("Please load data in Step 1 first.")
        return
    
    # Initialize cleaned df if not present
    if st.session_state.df_cleaned is None:
        st.session_state.df_cleaned = st.session_state.df.copy()
        
    df = st.session_state.df_cleaned
    
    st.subheader("Missing Values Handling")
    missing_cols = df.columns[df.isnull().any()].tolist()
    
    if missing_cols:
        col = st.selectbox("Select column with missing values", missing_cols)
        method = st.radio("Imputation Method", ["Mean", "Median", "Mode"])
        if st.button("Apply Imputation"):
            if method == "Mean" and pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].mean())
            elif method == "Median" and pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
            st.session_state.df_cleaned = df
            st.success(f"Applied {method} imputation to {col}")
            st.rerun()
    else:
        st.success("No missing values remaining.")

    st.subheader("Outlier Detection & Removal")
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if st.session_state.target_col in num_cols:
        num_cols.remove(st.session_state.target_col)
        
    outlier_method = st.selectbox("Detection Method", ["IQR Method", "Isolation Forest"])
    
    if st.button("Detect and Remove Outliers"):
        with st.spinner("Processing..."):
            initial_rows = len(df)
            
            if outlier_method == "IQR Method":
                for col in num_cols:
                    Q1 = df[col].quantile(0.25)
                    Q3 = df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower = Q1 - 1.5 * IQR
                    upper = Q3 + 1.5 * IQR
                    df = df[(df[col] >= lower) & (df[col] <= upper)]
            
            elif outlier_method == "Isolation Forest":
                df_enc, _ = encode_categorical(df.dropna())
                iso = IsolationForest(contamination=0.05, random_state=42)
                yhat = iso.fit_predict(df_enc[num_cols])
                mask = yhat != -1
                df = df.dropna()[mask]
                
            st.session_state.df_cleaned = df
            st.success(f"Removed {initial_rows - len(df)} outlier rows using {outlier_method}.")
            st.write(f"Current shape: {df.shape}")

def step_4_feature_selection():
    st.header("4. Feature Selection")
    if st.session_state.df_cleaned is None:
        st.warning("Please complete Step 3 first.")
        return
        
    df = st.session_state.df_cleaned
    target = st.session_state.target_col
    
    if target not in df.columns:
        st.error(f"Target column '{target}' not found in cleaned dataset. Please reset your pipeline in Step 1.")
        return
    
    # Must encode categoricals for algorithm-based selection to work perfectly
    df_enc, encoders = encode_categorical(df.dropna())
    st.session_state.encoders = encoders
    
    X = df_enc.drop(columns=[target])
    y = df_enc[target]
    
    method = st.radio("Selection Method", ["All Features", "Variance Threshold", "Correlation with Target"])
    
    if st.button("Apply Selection"):
        selected_features = X.columns.tolist()
        
        if method == "Variance Threshold":
            vt = VarianceThreshold(threshold=0.01) # Drop near-zero variance
            vt.fit(X)
            selected_features = X.columns[vt.get_support()].tolist()
            
        elif method == "Correlation with Target":
            corrs = X.corrwith(y).abs()
            # Keep features with > 0.05 correlation
            selected_features = corrs[corrs > 0.01].index.tolist()
            if not selected_features:
                selected_features = X.columns.tolist() # Fallback
                
        st.session_state.features = selected_features
        st.success(f"Selected {len(selected_features)} features.")
        st.write("Current Features:", selected_features)

def step_5_data_split():
    st.header("5. Data Split")
    if st.session_state.features is None:
        st.warning("Please complete Step 4 first.")
        return
        
    split_ratio = st.slider("Train Split Percentage (%)", min_value=50, max_value=90, value=80, step=5)
    
    if st.button("Split Data"):
        df = st.session_state.df_cleaned.dropna()
        target = st.session_state.target_col
        
        if target not in df.columns:
            st.error(f"Target column '{target}' not found. Please reset your pipeline in Step 1.")
            return
            
        df_enc, _ = encode_categorical(df) # rely on previously saved encoders natively
        
        X = df_enc[st.session_state.features]
        y = df_enc[target]
        
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=(100-split_ratio)/100, random_state=42)
        
        # Scale numericals
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)
        
        st.session_state.X_train = X_tr
        st.session_state.X_test = X_te
        st.session_state.y_train = y_tr
        st.session_state.y_test = y_te
        st.session_state.scaler = scaler
        
        st.success(f"Data Split Success! Train set: {X_tr.shape[0]} rows, Test set: {X_te.shape[0]} rows.")

def step_6_model_selection():
    st.header("6. Model Selection")
    model_choice = st.selectbox("Select Algorithm", ["Logistic Regression", "Random Forest", "SVM"])
    st.session_state.model_name = model_choice
    st.success(f"Selected: {model_choice}. Proceed to Step 7 to Train.")

def step_7_training():
    st.header("7. Model Training")
    if st.session_state.X_train is None:
        st.warning("Please complete Data Split (Step 5) first.")
        return
        
    k_folds = st.number_input("K value for K-Fold CV", min_value=2, max_value=10, value=5)
    
    if st.button("Train Model"):
        with st.spinner(f"Training {st.session_state.model_name} with {k_folds}-Fold CV..."):
            X, y = st.session_state.X_train, st.session_state.y_train
            
            if st.session_state.model_name == "Logistic Regression":
                model = LogisticRegression(max_iter=1000)
            elif st.session_state.model_name == "Random Forest":
                model = RandomForestClassifier(n_estimators=50, random_state=42)
            else: # SVM
                model = SVC(probability=True, random_state=42)
                
            # CV
            cv = KFold(n_splits=k_folds, shuffle=True, random_state=42)
            scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
            
            # Final Fit
            model.fit(X, y)
            st.session_state.model = model
            
            st.success("Training Complete!")
            st.write(f"**CV Accuracy Scores:** {np.round(scores, 4)}")
            st.write(f"**Average CV Accuracy:** {scores.mean():.4f}")

def step_8_metrics():
    st.header("8. Performance Metrics")
    if st.session_state.model is None:
        st.warning("Please train a model in Step 7 first.")
        return
        
    model = st.session_state.model
    X_tr, y_tr = st.session_state.X_train, st.session_state.y_train
    X_te, y_te = st.session_state.X_test, st.session_state.y_test
    
    train_pred = model.predict(X_tr)
    test_pred = model.predict(X_te)
    
    train_acc = accuracy_score(y_tr, train_pred)
    test_acc = accuracy_score(y_te, test_pred)
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Training Accuracy", f"{train_acc*100:.2f}%")
    with col2:
        st.metric("Testing Accuracy", f"{test_acc*100:.2f}%")
        
    if train_acc - test_acc > 0.10:
        st.warning("⚠️ High chance of OVERFITTING detected (Train Acc >> Test Acc).")
    elif test_acc - train_acc > 0.05:
        st.info("ℹ️ Test accuracy is higher than Train. Might be UNDERFITTING or due to dropout/regularization.")
    else:
        st.success("✅ Model generalized well!")

    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_te, test_pred)
    fig = px.imshow(cm, text_auto=True, color_continuous_scale='Blues', 
                    title="Confusion Matrix", labels=dict(x="Predicted", y="Actual"))
    st.plotly_chart(fig)
    
    st.subheader("Classification Report")
    report = classification_report(y_te, test_pred, output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose())

def step_9_tuning():
    st.header("9. Hyperparameter Tuning")
    if st.session_state.model is None:
        st.warning("Please train a base model in Step 7 first.")
        return
        
    st.write("Tune the selected model using GridSearchCV.")
    if st.button("Run GridSearchCV"):
        with st.spinner("Tuning model... This may take a while depending on dataset size."):
            X, y = st.session_state.X_train, st.session_state.y_train
            
            # Using very small grids to avoid locking app
            if st.session_state.model_name == "Logistic Regression":
                param_grid = {'C': [0.1, 1, 10], 'solver': ['lbfgs', 'liblinear']}
                grid = GridSearchCV(LogisticRegression(max_iter=1000), param_grid, cv=3)
            elif st.session_state.model_name == "Random Forest":
                param_grid = {'n_estimators': [50, 100], 'max_depth': [None, 10, 20]}
                grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3)
            else: # SVM
                param_grid = {'C': [0.1, 1], 'kernel': ['linear', 'rbf']}
                grid = GridSearchCV(SVC(probability=True, random_state=42), param_grid, cv=3)
                
            grid.fit(X, y)
            st.session_state.model = grid.best_estimator_
            
            st.success("Tuning Complete!")
            st.write(f"**Best Parameters:** {grid.best_params_}")
            st.write(f"**Best CV Score:** {grid.best_score_:.4f}")
            st.info("The active model has been updated to the tuned version. Check Step 8 for new metrics.")

def step_10_dashboard():
    st.header("10. Final Prediction Dashboard")
    if st.session_state.model is None:
        st.warning("Please train a model first to open the dashboard.")
        return
        
    st.write("Use the tuned pipeline to make new predictions.")
    
    # Generate UI based on selected features dynamically
    features = st.session_state.features
    df = st.session_state.df_cleaned.dropna()
    encoders = st.session_state.encoders
    
    input_data = {}
    
    st.subheader("Applicant Details")
    # Batch inputs horizontally
    cols = st.columns(3)
    for i, feature in enumerate(features):
        col = cols[i % 3]
        if pd.api.types.is_numeric_dtype(df[feature]):
            min_val = float(df[feature].min())
            max_val = float(df[feature].max())
            mean_val = float(df[feature].mean())
            input_data[feature] = col.number_input(f"{feature}", min_value=min_val, max_value=max_val, value=mean_val)
        else: # categorical
            classes = df[feature].astype(str).unique().tolist()
            input_data[feature] = col.selectbox(f"{feature}", classes)
            
    if st.button("Predict 🚀", type="primary"):
        input_df = pd.DataFrame([input_data])
        
        # Apply encoding
        for col in input_df.columns:
            if col in encoders:
                try:
                    # In case of unseen mapping:
                    input_df[col] = encoders[col].transform(input_df[col].astype(str))
                except:
                    # simplistic fallback
                    input_df[col] = 0 
                
        # Apply scaling
        input_scaled = st.session_state.scaler.transform(input_df)
        
        # Predict
        pred = st.session_state.model.predict(input_scaled)[0]
        
        # Display Result
        # For Risk_Flag: 0 = No Risk (Approved), 1 = Risk (Not Approved) typically
        if int(pred) == 0:
            st.success("🎉 FINAL DECISION: LOAN APPROVED (Low Risk)")
        else:
            st.error("❌ FINAL DECISION: LOAN NOT APPROVED (High Risk)")


# --- SIDEBAR NAVIGATION ---
st.sidebar.title("ML Pipeline Navigation")
steps = {
    "1. Input Data": step_1_input,
    "2. Exploratory Data Analysis": step_2_eda,
    "3. Data Cleaning": step_3_cleaning,
    "4. Feature Selection": step_4_feature_selection,
    "5. Data Split": step_5_data_split,
    "6. Model Selection": step_6_model_selection,
    "7. Model Training": step_7_training,
    "8. Performance Metrics": step_8_metrics,
    "9. Hyperparameter Tuning": step_9_tuning,
    "10. Final Dashboard": step_10_dashboard
}

selection = st.sidebar.radio("Go to step:", list(steps.keys()))

st.sidebar.markdown("---")
st.sidebar.info("Upload dataset, navigate sequentially, and interact with widgets to build the model.")

# Execute selected step
steps[selection]()

