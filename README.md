# E-Commerce Delivery Delay Predictor

A machine learning web application built with **Streamlit** and **scikit-learn** that predicts whether an e-commerce order will arrive **on time** or be **delayed** based on order, shipping, route, weather, and traffic details.

## Overview

The project separates model training from the web interface:
- **`train_model.py`** loads and deduplicates the dataset, builds a preprocessing and classification `Pipeline`, evaluates performance on a held-out 20% stratified test split, and serializes the trained model with `joblib`.
- **`app.py`** loads the pre-trained `ecommerce_delivery.pkl` pipeline and provides a clean, dark-themed form where users can enter order details and get an instant prediction.

## Project Structure

```text
delivery-delay-streamlit/
├── .streamlit/
│   └── config.toml                 # Locked black/dark theme configuration
├── .gitignore                      # Excludes virtual environment and cache files
├── app.py                          # Streamlit web app (prediction UI)
├── ecommerce_delivery.pkl          # Saved scikit-learn Pipeline (~16.7 MB)
├── ecommerce_delivery_dataset.csv  # Source dataset (4,000 rows, 20 columns)
├── README.md                       # Project documentation
├── requirements.txt                # Pinned Python dependencies
└── train_model.py                  # Training and evaluation script
```

## Dataset

Source file: `ecommerce_delivery_dataset.csv`
- **Rows:** 4,000 raw records (**3,984 unique orders** after dropping duplicate `Order_ID`s)
- **Target column:** `Delivery_Delayed` (`0` = On Time [65.4%], `1` = Delayed [34.6%])
- **Input features (18):**
  - **Order:** `Product_Category`, `Order_Value_INR`, `Payment_Method`, `Order_Priority`, `Customer_Type`, `Package_Weight_KG`
  - **Logistics:** `Shipping_Method`, `Delivery_Partner`, `Distance_KM`, `Warehouse_Processing_Hours`, `Estimated_Transit_Hours`, `Delivery_Partner_Workload`
  - **Conditions:** `Delivery_Route_Complexity`, `Weather_Condition`, `Traffic_Level`, `Public_Holiday`, `Day_Of_Week`, `Delivery_Area_Type`
- **Missing values:** Present across 8 columns (`Order_Value_INR`, `Distance_KM`, `Warehouse_Processing_Hours`, `Estimated_Transit_Hours`, `Package_Weight_KG`, `Weather_Condition`, `Traffic_Level`, `Delivery_Partner_Workload`) and handled automatically inside the training pipeline.

## Model & Evaluation

Both preprocessing and modeling are bundled inside a single scikit-learn `Pipeline` (`ColumnTransformer` + `RandomForestClassifier`) fitted strictly on the training split to prevent data leakage:

| Step | Configuration |
| --- | --- |
| Train / test split | 80% / 20%, stratified (`random_state=42`, 797 test rows) |
| Numeric features | `SimpleImputer(strategy="median")` |
| Categorical features | `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` |
| Classifier | `RandomForestClassifier(n_estimators=100, random_state=42)` |

### Test Set Results (797 unseen orders)

- **Accuracy:** `69.64%` *(vs. `65.36%` majority-class baseline)*

| Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| `0` (On Time) | 0.71 | 0.91 | 0.80 | 521 |
| `1` (Delayed) | 0.63 | 0.30 | 0.41 | 276 |
| **Macro avg** | 0.67 | 0.60 | 0.60 | 797 |
| **Weighted avg** | 0.68 | 0.70 | 0.66 | 797 |

**Confusion matrix** (`[[TN, FP], [FN, TP]]`):

```text
                  Predicted: 0   Predicted: 1
Actual: 0 (On Time)        472             49
Actual: 1 (Delayed)        193             83
```

## Tech Stack

- **Python** `3.12`
- **Streamlit** `1.68.0` — web interface
- **scikit-learn** `1.10.0` — preprocessing pipeline and Random Forest classifier
- **pandas** `3.1.2` — CSV loading and input DataFrame handling
- **joblib** `1.6.0` — saving and loading the trained pipeline

Exact versions are pinned in `requirements.txt` so `ecommerce_delivery.pkl` deserializes cleanly.

## Getting Started

### 1. Clone the repository
```powershell
git clone https://github.com/vanyexe/delivery-delay-streamlit.git
cd delivery-delay-streamlit
```

### 2. Create a virtual environment and install dependencies (Windows PowerShell)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

On macOS / Linux:
```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 3. Run the web app
```powershell
.venv\Scripts\streamlit.exe run app.py
```

### 4. Re-train and evaluate the model (optional)
The repository already includes `ecommerce_delivery.pkl`. To re-train from scratch and print evaluation metrics:
```powershell
.venv\Scripts\python.exe train_model.py
```

## Deployment (Streamlit Community Cloud)

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** and select `vanyexe/delivery-delay-streamlit` on branch `main`.
3. Set **Main file path** to `app.py`.
4. Open **Advanced settings** and choose **Python version `3.12`**.
5. Click **Deploy**.

## Notes & Limitations

- Because the dataset is imbalanced (~65% on time / ~35% delayed), the default model achieves stronger precision than recall on delayed orders (`0.63` vs `0.30`). If catching more delays is preferred over overall accuracy, setting `class_weight="balanced"` in `RandomForestClassifier` raises delay recall to roughly `0.47` with a small accuracy trade-off (`67.50%`).
- `app.py` loads `ecommerce_delivery.pkl` by relative filename, so run `streamlit run app.py` from the repository root.
