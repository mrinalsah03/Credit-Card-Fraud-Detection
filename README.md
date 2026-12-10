# 💳 FraudGuard – Credit Card Fraud Detection

FraudGuard is a Machine Learning-based credit card fraud detection system that identifies potentially fraudulent transactions using trained classification models. It provides an interactive Streamlit dashboard for transaction analysis, fraud prediction, and model performance evaluation.

## 🚀 Project Overview

Credit card fraud is a major challenge in digital payments. FraudGuard uses Machine Learning algorithms to analyze transaction patterns and classify transactions as legitimate or potentially fraudulent.

The application provides an easy-to-use dashboard where users can upload transaction data, view predictions, analyze fraud probabilities, and explore model evaluation metrics.

## ✨ Features

- **Fraud Detection:** Identifies potentially fraudulent credit card transactions.
- **CSV Upload:** Upload transaction datasets for bulk prediction.
- **Manual Prediction:** Enter transaction details to check fraud probability.
- **Interactive Dashboard:** View transaction statistics and prediction results.
- **Model Comparison:** Compare different Machine Learning algorithms.
- **Performance Analysis:** View accuracy, precision, recall, F1-score, PR-AUC, and ROC-AUC.
- **Visualizations:** Confusion matrix, Precision-Recall curve, and ROC curve.
- **Downloadable Results:** Download prediction results for further analysis.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas & NumPy | Data processing |
| Scikit-learn | Machine Learning |
| Imbalanced-learn | Handling imbalanced data using SMOTE |
| XGBoost | Gradient boosting model |
| Matplotlib & Seaborn | Data visualization |
| Joblib | Model serialization |
| Streamlit | Interactive web application |

## 🤖 Machine Learning Models

The project implements and compares the following classification algorithms:

1. Logistic Regression
2. Random Forest
3. XGBoost

SMOTE (Synthetic Minority Over-sampling Technique) is used on the training data to handle class imbalance.

The best-performing model is selected based on Precision-Recall AUC (PR-AUC).

## 📊 Model Performance

The evaluation results of the selected model are:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 99.95% |
| Precision | 84.54% |
| Recall | 83.67% |
| F1-Score | 84.10% |
| PR-AUC | 0.8747 |
| ROC-AUC | 0.9731 |

These results are based on the project's held-out test dataset.


## 📸 Project Screenshots

### Dashboard Overview
![FraudGuard Dashboard](screenshots/dashboard.png)

### Fraud Detection
![Fraud Detection](screenshots/fraud_detection.png)

### Prediction Results
![Prediction Results](screenshots/prediction_results.png)

### Model Performance
![Model Performance](screenshots/model_performance.png)

## 📁 Project Structure

```text
Credit-Card-Fraud-Detection/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── creditcard.csv
│
├── models/
│   ├── best_model.pkl
│   ├── inference_artifacts.pkl
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   ├── model_comparison.csv
│   └── evaluation_results.csv
│
├── screenshots/
│   ├── confusion_matrix.png
│   ├── precision_recall_curve.png
│   └── roc_curve.png
│
└── src/
    ├── eda.py
    ├── preprocess.py
    ├── train.py
    └── evaluate.py
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/mrinalsah03/Credit-Card-Fraud-Detection.git
```

### 2. Navigate to the project directory

```bash
cd Credit-Card-Fraud-Detection
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

For macOS/Linux:

```bash
source .venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Download the dataset

Download the Credit Card Fraud Detection dataset from Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Create a `data` folder in the project directory and place the downloaded `creditcard.csv` file inside it.

**Note:** The dataset is not included in this GitHub repository because of its large file size.

### 7. Run the application

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## 📈 Evaluation Metrics

- **Accuracy:** Measures the overall percentage of correctly classified transactions.
- **Precision:** Measures how many transactions predicted as fraudulent were actually fraudulent.
- **Recall:** Measures how many actual fraudulent transactions were correctly detected.
- **F1-Score:** Provides a balance between precision and recall.
- **PR-AUC:** Measures performance across different precision and recall thresholds.
- **ROC-AUC:** Measures the model's ability to distinguish between legitimate and fraudulent transactions.

## 🔮 Future Enhancements

- Real-time fraud detection using live transaction data.
- Integration with payment gateway APIs.
- Advanced anomaly detection techniques.
- Cloud deployment for wider accessibility.
- Email or SMS alerts for suspicious transactions.
- Enhanced fraud analytics and reporting.

## 👩‍💻 Author

**Mrinal Sah**

Third-Year Information Technology Undergraduate  
MCT's Rajiv Gandhi Institute of Technology, Mumbai

GitHub: [@mrinalsah03](https://github.com/mrinalsah03)

---

⭐ If you find this project interesting, consider giving the repository a star!

**Disclaimer:** This project is developed for educational and demonstration purposes. Its predictions should not be treated as a replacement for production-grade financial fraud detection systems.
