# AI-Based Customer Feedback Analysis Using Machine Learning and NLP

A light-themed Streamlit dashboard that classifies customer feedback as **Positive / Neutral / Negative**,
surfaces common complaints, and compares four machine learning models, with no paid APIs or external services.

## Project overview
Businesses receive thousands of free-text reviews and reading them manually is slow and inconsistent.
This project cleans the text, converts it to TF-IDF features, predicts sentiment with a scikit-learn model,
categorises complaints from negative reviews, and presents everything in an interactive dashboard.

## Features
- **Home Dashboard**: metric cards (total, % positive / neutral / negative, model accuracy), sentiment donut, monthly trend, live quick check, top complaint categories, recent feedback.
- **Live Prediction**: type or pick an example review; get the sentiment, confidence gauge, class probabilities and likely complaint category.
- **Bulk CSV Analysis**: upload a CSV (or use the built-in sample), filter and search results, view charts, download the analyzed CSV.
- **Review Analytics**: sentiment filters and date range, net sentiment score, review-length analysis, most common words per sentiment.
- **Complaint Analysis**: common words/phrases and rule-based complaint categories (Product Quality, Delivery, Customer Service, Pricing, Other).
- **Model Comparison**: metrics table, grouped metric chart, training time, confusion matrices (counts or row percentages) and classification reports.

## Technologies
Python, pandas, NumPy, scikit-learn (TF-IDF), Plotly, Matplotlib, Streamlit, Joblib, pytest.
Preprocessing uses a dependency-free cleaner (scikit-learn stop-word list minus negations), so no NLTK downloads are needed.
The light theme is set in `.streamlit/config.toml` plus CSS in `src/ui.py`.

## Machine learning algorithms
| Algorithm | Role |
|---|---|
| Multinomial Naive Bayes (unigram TF-IDF) | Baseline |
| Multinomial Naive Bayes (improved) | TF-IDF 1-2 grams, chi² feature selection, grid search |
| Logistic Regression | Improved, class-weight balanced, tuned |
| Linear SVM (LinearSVC) | Improved, class-weight balanced, tuned (no probabilities) |
| Random Forest | Improved, balanced subsample weights, tuned |

All models share one stratified 80/20 split. TF-IDF and feature selection are fitted inside each scikit-learn
`Pipeline` on training data only (no leakage). Tuning uses `GridSearchCV` (macro-F1) on the training set only.
The best model by macro-F1 (tie-break: accuracy) is saved with Joblib.

## Installation (VS Code)
1. Install Python 3.10 or newer.
2. Open the project folder in VS Code (**File > Open Folder**) and open a terminal (**Terminal > New Terminal**).
3. Create and activate a virtual environment, then install the dependencies:
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (PowerShell / cmd)
source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
```
4. In VS Code press **Ctrl+Shift+P > Python: Select Interpreter** and choose the `.venv` interpreter.

## Execution commands
```bash
streamlit run app.py                         # start the dashboard (opens http://localhost:8501)
python -m src.train                          # (optional) retrain; uses data/training_data.csv if present, else the sample
python -m src.train --data path/to/file.csv  # train on an explicit file
python -m src.train --no-tune                # skip grid search (faster)
python -m pytest -q                          # run the tests
```
If `models/sentiment_model.pkl` is missing or was saved by an incompatible scikit-learn version, the app
retrains it automatically on the bundled data the first time it starts.

## Project structure
```
customer-feedback-analysis/
├── app.py                      Streamlit dashboard (6 pages)
├── .streamlit/config.toml     light theme
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── sample_feedback.csv     60-review DEMO sample (hand-written, NOT real customer data)
│   └── sample_reviews_source.txt
├── src/
│   ├── preprocessing.py        cleaning + CSV validation
│   ├── complaints.py           keyword complaint categories + common terms
│   ├── evaluate.py             metrics, confusion matrix, reports
│   ├── train.py                training, tuning, comparison, model selection
│   ├── predict.py              model loading + prediction
│   └── ui.py                   theme CSS, metric cards, chart styling
├── models/sentiment_model.pkl  created by training
├── results/                    model_comparison.csv, summary.json, confusion_matrices.json, ...
├── tests/                      preprocessing, prediction and complaint tests
└── docs/                       presentation_outline.md, screenshots/
```

## Dataset
**Sample (included):** `data/sample_feedback.csv` has 60 short, hand-written reviews (20 per class) with dates.
It exists only so the app runs out of the box. **It is not real data, and metrics from it are demonstration only.**

**Real training data (recommended):** use any public labelled review dataset, for example
- Amazon Reviews / Amazon Fine Food Reviews (Kaggle) with a 1-5 star rating
- Yelp reviews, Sentiment140 variants with a neutral class, or the Kaggle "Twitter US Airline Sentiment" set

Download it manually, save it as `data/training_data.csv` (git-ignored) with a text column
(`text`, `review`, `feedback`, ...) and either a `sentiment` column (Positive/Negative/Neutral)
or a numeric `rating` column (1-2 = Negative, 3 = Neutral, 4-5 = Positive). An optional `date` column enables trends.
Rename columns if needed; training picks `data/training_data.csv` automatically when it exists.

## Model evaluation results (SAMPLE data, demonstration only)
Produced by `python -m src.train` on the 60-review sample (48 train / 12 test). With only 12 test reviews,
a single review changes accuracy by 8 points, so **these numbers are not evidence of real-world performance**.
Re-run on a real dataset and use your own numbers.

| Model | Variant | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|
| Multinomial Naive Bayes | Improved | 0.667 | 0.722 | 0.667 | 0.676 |
| Multinomial Naive Bayes | Baseline | 0.583 | 0.606 | 0.583 | 0.589 |
| Logistic Regression | Improved | 0.583 | 0.606 | 0.583 | 0.589 |
| Linear SVM | Improved | 0.583 | 0.606 | 0.583 | 0.589 |
| Random Forest | Improved | 0.500 | 0.468 | 0.500 | 0.449 |

On this sample run, the best improved model (Multinomial NB with bigrams, chi² selection and tuning) scored +8.76 macro-F1
points and +8.33 accuracy points over the baseline on the test set. That difference is only 1 test review and could easily be noise.
Treat the improvement claim as unverified until reproduced on a real dataset.

## Evaluation metrics
Accuracy, macro precision, macro recall, macro F1 (primary, robust to class imbalance), weighted F1, confusion matrix and per-class classification report.

## Novelty / improvements over a basic classifier
Baseline = unigram TF-IDF + Multinomial NB. Improvements implemented: unigram+bigram TF-IDF with sublinear TF,
chi² feature selection, class-imbalance handling (class weights / NB prior toggle), grid-search tuning on macro-F1,
negation-preserving preprocessing, rule-based complaint categorisation and a business-oriented dashboard.
Improvement is reported **only** from measured test-set results above; no novelty claim is made beyond that.

## System architecture
`CSV / text → validation & cleaning → TF-IDF → feature selection → classifier → prediction (+ probability if supported) → dashboard`
Complaint path: negative reviews → keyword categoriser + n-gram counts.

## Sample input / output
Input: `The delivery was late and the box was damaged.`
Output (sample-trained model): `Negative`, with the model's predicted probability shown only when the selected model supports it
(Linear SVM does not, so no confidence is displayed then). Always accompanied by a limitations note.

## Complaint categories
Product Quality, Delivery, Customer Service, Pricing, Other, assigned by keyword matching (`src/complaints.py`), not a trained model.

## Screenshots
Run `streamlit run app.py`, capture each page and save the images in `docs/screenshots/` with the names below
(they are listed in `docs/screenshots/README.md`). Once saved they render here:

| Page | File |
|---|---|
| Home Dashboard | `docs/screenshots/home.png` |
| Live Prediction | `docs/screenshots/live-prediction.png` |
| Bulk CSV Analysis | `docs/screenshots/bulk-analysis.png` |
| Review Analytics | `docs/screenshots/review-analytics.png` |
| Complaint Analysis | `docs/screenshots/complaints.png` |
| Model Comparison | `docs/screenshots/model-comparison.png` |

<!-- After adding the images, replace the table above with:
![Home](docs/screenshots/home.png)
![Live prediction](docs/screenshots/live-prediction.png)
![Bulk analysis](docs/screenshots/bulk-analysis.png)
![Review analytics](docs/screenshots/review-analytics.png)
![Complaints](docs/screenshots/complaints.png)
![Model comparison](docs/screenshots/model-comparison.png)
-->

## Limitations
Sarcasm, mixed opinions and domain shift reduce accuracy; sentiment labels derived from star ratings are noisy; the keyword complaint rules are simple and English-only.

## Future enhancements
LSTM / transformer models (e.g. DistilBERT) as an extra comparison, topic modelling (LDA/BERTopic) for complaints, multilingual support, probability calibration for SVM, database storage.

## Upload to GitHub
```bash
git init
git add .
git commit -m "Customer feedback analysis project"
git branch -M main
git remote add origin https://github.com/<your-username>/customer-feedback-analysis.git
git push -u origin main
```
No passwords, API keys or credentials are used or stored. `.gitignore` excludes large data (`data/training_data.csv`), the model file and any `.streamlit/secrets.toml`.
Project homepage successfully published using GitHub Pages.
