# 📊 Telco Customer Churn Analysis

## 🔎 Project Overview
This project explores the **Telco Customer Churn dataset** to identify factors that drive customer churn and to provide actionable recommendations for retention.  
Churn is a major issue for subscription businesses, and understanding the drivers helps reduce revenue loss and improve customer satisfaction.  

## 🗂️ Dataset
- **Source:** [Telco Customer Churn Dataset](https://www.kaggle.com/blastchar/telco-customer-churn)  
- **Rows:** 7,043 customers  
- **Columns:** 21 features including `gender`, `tenure`, `Contract`, `MonthlyCharges`, `PaymentMethod`, and `Churn`.  
- **Target:** `Churn` (`Yes` / `No`)  

## ⚙️ Workflow
1. **Data Cleaning**  
   - Converted `TotalCharges` to numeric  
   - Filled missing values with median  
   - Stripped extra whitespace from categorical fields  

2. **Exploratory Data Analysis (EDA)**  
   - Churn distribution  
   - Tenure vs Churn  
   - MonthlyCharges vs Churn  
   - Contract type vs Churn  
   - Correlation heatmap  

3. **Outputs**  
   - Visuals saved to `/outputs`  
   - Key summary tables (`churn_rate.csv`, `contract_churn_table.csv`, etc.)  

---

## 📈 Key Findings
- **Overall churn rate:** ~26% of customers churned.  
- **Contract type:**  
  - *Month-to-month* contracts have the **highest churn** (≈ 43%).  
  - *Two-year* contracts have the **lowest churn** (< 5%).  
- **Tenure:**  
  - Customers in their **first 6 months** are most likely to churn.  
  - Long-tenure customers (49+ months) are loyal.  
- **Monthly Charges:**  
  - Higher monthly charges → higher churn tendency.  
  - Customers in the **highest quartile of charges** churn almost twice as much as the lowest.  
- **Correlations:** `TotalCharges` is strongly correlated with `tenure`; `MonthlyCharges` moderately correlated with churn.  

---

## 💡 Recommendations
1. **Retention offers for early-life customers (0–6 months)** – loyalty discounts, onboarding programs.  
2. **Incentivise month-to-month customers** to move to 12/24-month contracts.  
3. **Address high-charge customers** with bundles, flexible payment plans, or discounts.  
4. Monitor churn by **tenure cohort** and **monthly charges quartile** regularly.  

---

## 🛠️ Tech Stack
- **Python 3.11**  
- **Libraries:** `pandas`, `matplotlib`, `seaborn`, `scikit-learn`  
- **IDE:** PyCharm  

---

## ▶️ How to Run
1. Clone the repo  
2. Install requirements:  
   ```bash
   pip install -r requirements.txt

## ✍️ Prepared by:
- **Tanvir Akhter Shakib**
- 📍 London, UK | MSc Data Science & Analytics (in progress) | Data Analyst & Salesforce Developer