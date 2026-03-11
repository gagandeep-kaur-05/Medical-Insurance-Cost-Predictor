# Medical Insurance Cost Predictor 🏥

This project builds a machine learning pipeline to predict individual medical insurance charges. It explores the impact of feature engineering—specifically BMI categorization, age grouping, and smoker-BMI interactions—on model accuracy.

## 🎯 Project Objectives
- **Feature Engineering:** Create meaningful categories and interaction terms to capture non-linear relationships.
- **Outlier Management:** Implement the Interquartile Range (IQR) method to ensure model robustness.
- **Model Comparison:** Evaluate the performance difference between Linear Regression and Random Forest Regressor.
- **Deployment:** Provide a user-friendly Streamlit web interface for real-time predictions.

## 📊 Dataset
The project uses the [Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance) from Kaggle.
- **Features:** Age, Sex, BMI, Children, Smoker, Region.
- **Target:** Charges (Individual medical costs billed by health insurance).

## 🛠️ Tech Stack
- **Language:** Python 3.8+
- **Machine Learning:** Scikit-Learn
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Deployment:** Streamlit

## 🚀 Key Features Implemented
1. **BMI Categorization:** Classified BMI into Underweight, Normal, Overweight, and Obese.
2. **Interaction Term:** Created a `smoker x BMI` feature, acknowledging that smoking has a multiplicative effect on health costs for higher BMI individuals.
3. **Outlier Handling:** Removed data points beyond $1.5 \times IQR$ to prevent model skewing.
4. **Pipeline Architecture:** Used Scikit-Learn `Pipeline` and `ColumnTransformer` for clean, reproducible preprocessing.

## 📈 Model Performance
| Model | MAE | RMSE | R² Score |
| :--- | :--- | :--- | :--- |
| **Linear Regression** | 2809.06 | 5214.70 | 0.5641 |
| **Random Forest** | 2714.25 | 5296.01 | 0.5504 |

*Note: Performance may vary based on the specific train-test split and outlier threshold.*

## 💻 Installation & Usage

1. **Clone the repository:**
   
   git clone [https://github.com/gagandeep-kaur-05/Medical-Insurance-Cost-Predictor.git](https://github.com/gagandeep-kaur-05/Medical-Insurance-Cost-Predictor.git)
   cd Medical-Insurance-Cost-Predictor

2. **Install dependencies:**
   pip install -r requirements.txt
   
3. **Run the Model Training script:**

   python train_model.py

4. **Launch the Streamlit App:**

   streamlit run app.py