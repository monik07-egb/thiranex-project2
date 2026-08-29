# Predictive Modeling Using Machine Learning

## 📌 Project Overview

This project focuses on **Predictive Modeling Using Machine Learning** to classify students based on their level of interaction with educational resources.

The project uses student academic and behavioral data and applies supervised machine learning algorithms to predict whether a student belongs to a **low or high resource-usage category**.

Two classification algorithms are implemented:

* Decision Tree Classifier
* Random Forest Classifier

The models are evaluated using prediction results and accuracy.

---

## 🎯 Objectives

The main objectives of this project are:

* Analyze student academic and behavioral data.
* Clean and preprocess the dataset.
* Remove duplicate records.
* Encode categorical variables into numerical values.
* Create a binary target variable representing resource usage.
* Split the dataset into training and testing sets.
* Train Decision Tree and Random Forest models.
* Predict student resource-usage levels.
* Evaluate model performance using accuracy.

---

## 📊 Dataset

The project uses the **xAPI-Edu-Data** dataset.

The dataset contains **480 student records** and **17 original columns**. The features include student demographics, academic information, participation, parental information, and resource usage.

### Important Features

| Feature                    | Description                               |
| -------------------------- | ----------------------------------------- |
| `gender`                   | Student gender                            |
| `NationalITy`              | Student nationality                       |
| `PlaceofBirth`             | Place of birth                            |
| `StageID`                  | Educational stage                         |
| `GradeID`                  | Grade level                               |
| `SectionID`                | Student section                           |
| `Topic`                    | Subject/topic                             |
| `Semester`                 | Semester                                  |
| `Relation`                 | Parent/guardian relationship              |
| `raisedhands`              | Number of times student raised their hand |
| `VisITedResources`         | Number of educational resources visited   |
| `AnnouncementsView`        | Number of announcements viewed            |
| `Discussion`               | Number of discussion activities           |
| `ParentAnsweringSurvey`    | Whether parent answered the survey        |
| `ParentschoolSatisfaction` | Parent satisfaction with school           |
| `StudentAbsenceDays`       | Student absence category                  |
| `Class`                    | Student performance class                 |

---

## 🛠️ Technologies Used

* Python 3
* Jupyter Notebook
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

### Machine Learning Algorithms

* `DecisionTreeClassifier`
* `RandomForestClassifier`

### Evaluation Metrics

* Accuracy Score
* Classification Report
* Confusion Matrix
* ROC Curve
* AUC

---

## 🔄 Project Workflow

```text
Dataset
   ↓
Data Loading
   ↓
Data Inspection
   ↓
Missing Value Checking
   ↓
Duplicate Removal
   ↓
Categorical Encoding
   ↓
Feature & Target Creation
   ↓
Train-Test Split
   ↓
Decision Tree Model
   ↓
Random Forest Model
   ↓
Predictions
   ↓
Model Evaluation
```

---

## 🧹 Data Preprocessing

### 1. Data Loading

The dataset is loaded using Pandas:

```python
df = pd.read_csv("xAPI-Edu-Data.csv")
```

### 2. Missing Value Check

The dataset was checked for missing values. All 17 columns contained **480 non-null values**, indicating no missing values in the dataset.

### 3. Duplicate Removal

The dataset initially contained **2 duplicate records**.

```python
df = df.drop_duplicates()
```

After removing duplicates, the duplicate count became zero.

### 4. Categorical Encoding

Categorical columns were converted into numerical values using `LabelEncoder`.

```python
encoder = LabelEncoder()

for column in df.select_dtypes(include="object").columns:
    df[column] = encoder.fit_transform(df[column])
```

This converts categorical information into numerical form so that it can be used by the machine learning models.

---

## 🎯 Target Variable

A binary target variable called `ResourceLevel` was created using the median value of `VisITedResources`.

```python
median_value = df["VisITedResources"].median()

df["ResourceLevel"] = (
    df["VisITedResources"] >= median_value
).astype(int)
```

The resulting target distribution was:

* Class `0`: 236 records
* Class `1`: 242 records

The original `VisITedResources` column was then removed from the input features to prevent it from directly determining the target.

---

## 📚 Train-Test Split

The dataset was divided into:

* **80% training data**
* **20% testing data**

A `random_state` of 42 was used for reproducibility, and stratification was applied to maintain the target-class distribution.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

The resulting datasets were:

```text
Training data: (382, 16)
Testing data: (96, 16)
```

---

## 🌳 Decision Tree Classifier

A Decision Tree Classifier was trained on the training dataset.

```python
dt_model = DecisionTreeClassifier(
    random_state=42
)

dt_model.fit(X_train, y_train)

dt_prediction = dt_model.predict(X_test)
```

The Decision Tree provides an interpretable machine learning approach because its predictions can be represented through decision rules.

---

## 🌲 Random Forest Classifier

A Random Forest Classifier was also implemented using **100 decision trees**.

```python
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_prediction = rf_model.predict(X_test)
```

Random Forest combines multiple decision trees and generally provides a more robust prediction than an individual decision tree.

---

## 📈 Model Evaluation

The Random Forest model achieved the following accuracy on the test dataset:

**Accuracy = 0.84375**

or

**Accuracy = 84.375%**

The notebook also generates prediction results comparing actual and predicted resource-level classes.

---

## 🔍 Results

The project demonstrates that machine learning can be used to classify students according to their educational resource usage.

The **Random Forest model achieved 84.375% accuracy** on the test set, indicating good predictive performance for the binary classification task.

### Key Insights

* Student interaction with educational resources can be modeled using machine learning.
* Data preprocessing is an important step before model training.
* Duplicate records were successfully identified and removed.
* Categorical features were converted into numerical representations.
* The target variable was converted into two resource-usage categories.
* Random Forest provided strong predictive performance with an accuracy of 84.375%.
* Accuracy gives an overall measure of correct predictions, while classification reports provide more detailed information about precision, recall, and F1-score.

---

## 📁 Project Structure

```text
Predictive-Modeling-ML/
│
├── Untitled-1(1).ipynb
├── xAPI-Edu-Data.csv
└── README.md
```

---

## ▶️ How to Run the Project

### 1. Clone the repository

```bash
git clone <your-repository-link>
```

### 2. Install required libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### 3. Open the Jupyter Notebook

```bash
jupyter notebook
```

### 4. Open

```text
Untitled-1(1).ipynb
```

### 5. Make sure the dataset

```text
xAPI-Edu-Data.csv
```

is present in the same project directory.

### 6. Run all notebook cells

Run the cells from top to bottom to reproduce the preprocessing, model training, predictions, and evaluation.

---

## 📌 Conclusion

This project demonstrates the application of supervised machine learning for student resource-usage classification. The workflow includes data inspection, preprocessing, categorical encoding, target creation, train-test splitting, model training, prediction, and evaluation.

The Random Forest classifier achieved **84.375% test accuracy**, demonstrating that ensemble-based machine learning can effectively classify students into the defined resource-usage categories.

---


*Predictive Modeling Using Machine Learning*
