# Customer Review Analysis of Food-Delivery Apps

A machine-learning system that reads Swiggy and Zomato app reviews and predicts
whether each one is Positive, Neutral or Negative. Built for the NLP and Text Mining
course 

## What it does
- Scrapes real reviews from the Google Play Store (google-play-scraper)
- Cleans and preprocesses the text (NLTK): emojis, contractions, stop words,
  negation handling, lemmatization
- Compares Bag of Words and TF-IDF with a Multinomial Naive Bayes classifier
- Shows everything in a Streamlit app with a live review analyzer

## Results
- Reviews analysed: [X]
- Selected representation: [BoW / TF-IDF]
- Accuracy: [X]%  |  Macro-F1: [X]

## Labels
Star ratings are converted to 3 classes: 1-2 Negative, 3 Neutral, 4-5 Positive.

## App pages
Home, Live Analyzer, Dataset Explorer, Text Pipeline, BoW vs TF-IDF

## Project structure
app.py              Streamlit app
nlp_utils.py        Cleaning, preprocessing and prediction code
requirements.txt    Dependencies
data/               Raw and cleaned review data, model comparison
models/             Saved model, vectorizer and settings

## Run locally
pip install -r requirements.txt
python -m streamlit run app.py

## Data and limitations
- Source: public Google Play Store review pages; reviewer names are not stored.
- The scraping library is unofficial and can break if Google changes its pages.
- The Neutral class has few examples, so it is predicted poorly.
- Naive Bayes cannot understand sarcasm or mixed sentences.
