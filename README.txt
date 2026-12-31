# Emotion AI — Streamlit GUI

## 1. Save your trained model
Open `SAVE_MODEL_FROM_NOTEBOOK.py`, copy its code into a new notebook cell, and run it **immediately after the model training block you want to deploy**. The example saves XGBoost. Do not run another vectorizer-training cell before saving, because the app must load the exact vectorizer used with that model.

To deploy Naive Bayes or Logistic Regression, change `XGBModel` to `NBModel` or `LogModel` and run the save cell immediately after that model's training block.

## 2. Put files together
Keep these files in one folder:
- `app.py`
- `emotion_model.pkl`
- `tfidf_vectorizer.pkl`
- `emotion_labels.pkl`

## 3. Install packages
```bash
pip install -r requirements.txt
```

## 4. Start the app
```bash
streamlit run app.py
```

The GUI accepts English text and displays the predicted emotion and probability scores when the model supports `predict_proba`. Its preprocessing is designed to match the broad steps in your notebook. Keep training and inference preprocessing consistent for best results.
