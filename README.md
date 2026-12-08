# Customer Review Analysis of Food-Delivery Apps

**Live demo:** https://customer-review-analysis-mini-project-1.streamlit.app/

A machine-learning system that reads Swiggy and Zomato app reviews and predicts whether each one is
Positive, Neutral or Negative.

## What it does
- Scrapes real reviews from the Google Play Store with `google-play-scraper`
- Cleans and preprocesses the text with NLTK: emojis, contractions, stop words, negation handling, lemmatization
- Compares Bag of Words and TF-IDF using a Multinomial Naive Bayes classifier
- Shows everything in a Streamlit app, including a live review analyzer that explains its predictions

## Results
- Reviews analysed: [X]
- Selected representation: [BoW / TF-IDF] (highest macro-F1)
- Accuracy: [X]%  |  Macro-F1: [X]

## Labels
Star ratings are converted into 3 classes: 1-2 stars = Negative, 3 stars = Neutral, 4-5 stars = Positive.

## App pages
| Page | What it shows |
|---|---|
| Home | Headline numbers, the pipeline steps and the data sources |
| Live Analyzer | Type a review and get the predicted sentiment, confidence and the words behind the decision |
| Dataset Explorer | The scraped reviews with filters, search and CSV download |
| Text Pipeline | A review cleaned and preprocessed step by step |
| BoW vs TF-IDF | Side-by-side results and a demo on real reviews |

## Project structure
```
.streamlit/config.toml     App theme
customer_review_analysis/
  app.py                   Streamlit app
  nlp_utils.py             Cleaning, preprocessing and prediction code
  requirements.txt         Dependencies
  data/                    Raw and cleaned reviews, model comparison
  models/                  Saved model, vectorizer and settings
```

## Pipeline
1. Web scraping (Google Play Store, rate-limited, reviewer names not stored)
2. Dataset creation: remove duplicates, empty and invalid reviews
3. Exploratory data analysis
4. Text cleaning and preprocessing
5. Train-test split (80/20, stratified), vectorizer fitted on the training set only
6. Bag of Words and TF-IDF features
7. Multinomial Naive Bayes training and evaluation (accuracy, precision, recall, F1, confusion matrix)
8. Model and vectorizer saved with joblib, then used by the Streamlit app

## Run locally
```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Run these commands inside the `customer_review_analysis` folder. Python 3.12 is recommended, because the
saved model was trained with scikit-learn 1.6.1.

## Deployment
Deployed on Streamlit Community Cloud. Settings used: branch `main`, main file
`customer_review_analysis/app.py`, Python 3.12.

## Data and limitations
- Source: public Google Play Store review pages. Reviewer names are not stored.
- The scraping library is unofficial and can break if Google changes its pages.
- Reviews are mostly English, so Hinglish text is handled poorly.
- Labels come from star ratings, so a few reviews have a label that does not match their text.
- The Neutral class has very few examples, so it is predicted poorly.
- Naive Bayes adds up word evidence and cannot understand sarcasm or mixed sentences.
- Possible improvements: more data, a balanced Neutral class and a transformer model such as BERT.
