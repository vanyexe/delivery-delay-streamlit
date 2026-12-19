# E-Commerce Delivery Delay Checker

A Streamlit web app that predicts whether an e-commerce order will be delivered on time or delayed using a `RandomForestClassifier` saved with `joblib`.

## Files
- `app.py` — Streamlit web page that loads `ecommerce_delivery.pkl` and predicts from user inputs.
- `train_model.py` — Cleans the dataset, trains the model pipeline, prints test metrics, and saves `ecommerce_delivery.pkl`.
- `ecommerce_delivery_dataset.csv` — Source dataset (4,000 rows; 3,984 unique `Order_ID`s after removing duplicates).
- `ecommerce_delivery.pkl` — Saved trained model pipeline (~16.7 MB).
- `requirements.txt` — Python package versions used to train and run the app.
- `.streamlit/config.toml` — Light theme settings.

## Setup (Windows PowerShell)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## Train & Evaluate the Model
```powershell
.venv\Scripts\python.exe train_model.py
```
Test split results (80/20 stratified split, `random_state=42`):
- Accuracy: `69.64%`
- Confusion matrix: `[[472, 49], [193, 83]]`
- Class `1` (Delayed): precision `0.63`, recall `0.30`

## Run the App Locally
```powershell
.venv\Scripts\streamlit.exe run app.py
```

## Deploy on Streamlit Community Cloud
1. Push these files to a GitHub repository.
2. Open https://share.streamlit.io, click **Create app**, and choose your repo and `main` branch.
3. Set **Main file path** to `app.py`.
4. Under **Advanced settings**, set **Python version** to `3.12`.
5. Click **Deploy**.
