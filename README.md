# Credit Card Fraud Detection — Completed

This project uses the supplied `fraudTrain.csv` and `fraudTest.csv` transaction datasets.

## Included
- Full training and test datasets supplied by the user.
- Feature engineering: transaction hour/day/month, customer age and customer-to-merchant distance.
- Removes direct identifiers such as card number, customer name, street address and transaction ID.
- Handles categorical features with one-hot encoding.
- Trains a class-weighted SGD logistic classifier suitable for large, imbalanced datasets.
- Evaluates on the separate supplied test file using ROC-AUC, average precision (PR-AUC), precision, recall, F1-score and confusion matrix.
- Saves the fitted preprocessing + model pipeline in `models/fraud_model.joblib`.
- Streamlit interface for interactive transaction scoring.

## Run on Windows
Open a terminal in this folder:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```

Training may take several minutes because the supplied CSV files are large. The model is evaluated on `fraudTest.csv`; it is not evaluated on its training data.

## Dataset columns
The expected label is `is_fraud` (0 = legitimate, 1 = fraud). The training and test CSV files are included under `data/`.

## Important
Fraud detection is highly imbalanced. ROC-AUC and especially average precision, recall and precision are more informative than accuracy alone. Adjust the Streamlit alert threshold to examine the false-positive/false-negative trade-off. This demo is not a production payment decision system.


## Completed training run (provided train/test split)
- Training rows: 1,296,675
- Test rows: 555,719
- ROC-AUC: 0.8804
- Average precision (PR-AUC): 0.1180
- Validation-selected alert threshold: 0.950997
- Test fraud precision: 0.18
- Test fraud recall: 0.49
- Test fraud F1-score: 0.26

The threshold was selected using a validation split from the training file; the separate test file was used for final evaluation. The relatively low precision reflects the severe class imbalance and means alerts should be manually reviewed.
