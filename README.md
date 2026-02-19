# 📊 San Francisco Employee Salaries — Data Analysis & Salary Prediction

## 📌 Project Overview

This project performs comprehensive Exploratory Data Analysis (EDA) and predictive modeling on the San Francisco Government Employee Salaries dataset (2011–2018).

The objective of this project is to:

- Analyze employee compensation structure
- Identify key salary drivers
- Detect and prevent data leakage
- Build a realistic predictive model
- Evaluate model performance using appropriate metrics

---

## 📂 Dataset Information

Dataset: San Francisco Government Payroll Records  
Time Period: 2011 – 2018  
Total Records: ~312,000  

### Key Features:
- EmployeeName
- JobTitle
- BasePay
- OvertimePay
- OtherPay
- Benefits
- TotalPay
- TotalPayBenefits
- Year

---

## 🧹 Data Cleaning & Preprocessing

### Salary Column Conversion

Salary columns were originally stored as object type due to non-numeric values like "Not Provided". These were converted to numeric using:

salary_cols = ['BasePay','OvertimePay','OtherPay','Benefits']
for col in salary_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

Invalid values were converted to NaN.

### Removing Invalid Records

Records with negative salary values were removed:

df = df[(df['BasePay'] >= 0) &
        (df['TotalPay'] >= 0) &
        (df['TotalPayBenefits'] >= 0)]

### Outlier Handling

Extreme compensation values were removed using the 90th percentile to reduce skew:

upper_limit = df['TotalPayBenefits'].quantile(0.90)
df = df[df['TotalPayBenefits'] <= upper_limit]

### Handling High Cardinality (JobTitle)

JobTitle contained 1000+ unique values. To prevent excessive dummy variables:

- Top 30 most frequent titles retained
- Others grouped as "Other"

top_titles = df['JobTitle'].value_counts().head(30).index
df['JobTitle'] = df['JobTitle'].apply(lambda x: x if x in top_titles else 'Other')

Then one-hot encoded:

df = pd.get_dummies(df, columns=['JobTitle'], drop_first=True)

---

## 📈 Exploratory Data Analysis

### Salary Trend Analysis

- Average total compensation increased steadily from 2011 to 2018.
- 2018 recorded the highest mean BasePay.
- Indicates structured salary growth over time.

### Correlation Analysis

Correlation heatmap revealed:

- BasePay ↔ TotalPayBenefits ≈ 0.96 (Very Strong)
- Benefits ↔ TotalPayBenefits ≈ 0.93 (Strong)
- OvertimePay & OtherPay show moderate impact

Insight:
Base salary and benefits are the primary contributors to total compensation.

### Workforce Insights

- Operational roles such as Transit Operators, Nurses, and Firefighters dominate workforce distribution.
- Executive-level roles (Chief positions) receive the highest compensation.
- Salary structure is hierarchical.

---

## 🚨 Data Leakage Detection & Prevention

Initial modeling produced unrealistically high performance due to data leakage.

Cause:
TotalPayBenefits is computed as:

BasePay + OvertimePay + OtherPay + Benefits

Including these features artificially inflates model accuracy.

Fix Applied:
Removed direct salary components before modeling:

df = df.drop(columns=[
    'BasePay',
    'OvertimePay',
    'OtherPay',
    'Benefits'
])

This ensures realistic predictive modeling.

---

## 🤖 Predictive Modeling

Model Used:
Linear Regression (Baseline Model)

Features Used:
- Encoded JobTitle
- Year

Train-Test Split:
- 70% Training
- 30% Testing
- random_state = 42

---

## 📊 Model Performance

Mean Absolute Error (MAE): ~35,736  
R² Score: ~0.27  

---

## 🔎 Model Interpretation

- Predictions differ from actual salary by approximately $35,000 on average.
- The model explains about 27% of the variation in total compensation.
- Job title and year alone are insufficient for high-accuracy salary prediction.

Additional features such as experience, department, seniority, and performance metrics would improve performance.

---

## 🎯 Key Findings

- Base pay is the dominant driver of total compensation.
- Benefits significantly increase total earnings.
- Salary structure reflects strong hierarchical patterns.
- Operational public service roles dominate workforce composition.
- Removing leakage drastically reduces artificial model performance.

---

## 🧠 Lessons Learned

- High R² does not guarantee a valid model.
- Correlation analysis helps detect leakage.
- Proper feature selection is critical in supervised learning.
- Realistic modeling requires understanding how the target variable is constructed.

---

## 🚀 Future Improvements

- Add department-level features
- Extract seniority indicators from JobTitle
- Apply Random Forest / Gradient Boosting
- Perform cross-validation
- Conduct residual analysis
- Apply log transformation for skew correction

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn

---

## 📌 Final Conclusion

This project demonstrates a complete data science workflow:

- Data cleaning and preprocessing
- Exploratory data analysis
- Data leakage detection and correction
- Predictive modeling
- Proper evaluation and interpretation

The analysis confirms that base salary and benefits are the strongest determinants of total compensation. However, when leakage is removed, predictive performance becomes realistic and highlights the need for richer feature engineering.

This project reflects practical machine learning discipline and real-world modeling considerations.