# Logistic Regression – Ad Click Prediction
**Course:** ARTI308 – Machine Learning

---

## Project Overview

This project builds a binary classification model using **Logistic Regression** to predict whether an internet user will click on an advertisement. Given a set of user behavioral and demographic features, the model learns to distinguish between users who clicked on an ad and those who did not.

---

## Dataset

**File:** `advertising.csv`  
**Size:** 1,000 rows × 10 columns

| Feature | Description |
|---|---|
| `Daily Time Spent on Site` | Minutes the user spends on the site per day |
| `Age` | Age of the user in years |
| `Area Income` | Average income of the user's geographical area |
| `Daily Internet Usage` | Average minutes per day the user is online |
| `Ad Topic Line` | Headline of the advertisement |
| `City` | City of the user |
| `Male` | Whether the user is male (1 = Yes, 0 = No) |
| `Country` | Country of the user |
| `Timestamp` | Time at which the user clicked or closed the ad |
| `Clicked on Ad` | **Target variable** – 1 (clicked) or 0 (not clicked) |

---

## Techniques Applied

### Task 1 – Data Loading & Exploration
- Loaded the dataset using `pandas`
- Used `.info()` and `.describe()` to understand data types, null values, and basic statistics

### Task 2 – Exploratory Data Analysis (EDA)
- **Age Histogram** – Distribution of user ages across the dataset
- **Jointplot: Age vs. Area Income** – Relationship between age and income level
- **KDE Jointplot: Age vs. Daily Time Spent on Site** – Density distribution of time spent by age group
- **Jointplot: Daily Time Spent vs. Daily Internet Usage** – Correlation between browsing habits
- **Pairplot (hue = Clicked on Ad)** – Visual separation of clicked vs. non-clicked users across all numeric features

### Task 3 – Model Training
- Selected features: `Daily Time Spent on Site`, `Age`, `Area Income`, `Daily Internet Usage`, `Male`
- Split data into training (67%) and testing (33%) sets using `train_test_split` with `random_state=42`
- Trained a `LogisticRegression` model using `scikit-learn`

### Task 4 – Evaluation
- Generated a **Confusion Matrix** to visualize true/false positives and negatives
- Generated a **Classification Report** showing precision, recall, F1-score, and accuracy per class


---

## Conclusion

The Logistic Regression model was trained to classify whether a user would click on an advertisement based on behavioral and demographic features. The EDA revealed clear patterns — for example, users who spend more time on the internet tend to click less on ads, while older users with lower internet usage are more likely to click. The final model was evaluated using a confusion matrix and classification report, providing a full picture of its precision and recall performance across both classes.
