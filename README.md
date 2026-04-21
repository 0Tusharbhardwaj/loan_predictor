# 🚀 Loan Approval Prediction System

An interactive, end-to-end Machine Learning pipeline and dashboard built with Python and Streamlit. This application allows users to process data, train machine learning models, and make real-time predictions for loan approvals.

## 🌟 Features

- **Automated Data Preprocessing**: Handles missing values and data scaling seamlessly.
- **Interactive Exploratory Data Analysis (EDA)**: Beautiful visualizations including Target Distribution and Correlation Heatmaps.
- **Outlier Detection & Feature Selection**: Advanced techniques like IQR Method, Isolation Forest, and Variance Thresholding.
- **Dynamic Model Selection & Training**: Choose between Logistic Regression, Random Forest, and SVM natively.
- **Hyperparameter Tuning**: Integrated `GridSearchCV` to find the absolute best model parameters.
- **Real-Time Prediction Dashboard**: Intuitive UI to input applicant details and get instant loan approval predictions.

## 🛠️ Technology Stack

- **Frontend / UI:** [Streamlit](https://streamlit.io/)
- **Data Manipulation:** Pandas & NumPy
- **Machine Learning Engine:** Scikit-Learn
- **Visualizations:** Plotly Express, Seaborn, Matplotlib

## 📦 Installation & Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/0Tusharbhardwaj/loan_predictor.git
   cd loan_predictor
   ```

2. **Install the dependencies**
   Make sure you have Python installed. Then run:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Application**
   ```bash
   streamlit run app.py
   ```
   *Alternatively, just double-click on `run.bat` (Windows).*

## 📊 Pipeline Overview (10 Steps)

1. **Data Loading**: Upload huge CSV datasets intuitively.
2. **EDA**: Interactive plotting of distributions.
3. **Data Cleaning**: Outlier detection and removal.
4. **Feature Selection**: Correlation metrics and thresholding.
5. **Data Split**: Real-time slider to split train/test sets.
6. **Model Selection**: Choose your preferred algorithm.
7. **Training**: K-Fold cross-validation configuration.
8. **Evaluation Metrics**: Confusion matrix and classification reports.
9. **Hyperparameter Tuning**: Optimize model performance.
10. **Final Prediction**: Live inference on new data.
