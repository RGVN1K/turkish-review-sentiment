# Predicting star ratings from Turkish product reviews

**Question:** How well can a simple, explainable model (TF-IDF + logistic regression) predict the 1-5 star rating of a Turkish e-commerce review, and where does it fail?

**Data:** [`turkish-nlp-suite/MusteriYorumlari`](https://huggingface.co/datasets/turkish-nlp-suite/MusteriYorumlari) (Hugging Face): ~104k product reviews scraped from Hepsiburada and Trendyol, labeled 1-5 stars, with ready splits (73,920 train / 15,000 validation / 15,000 test). License: CC BY-SA 4.0. The data is not included in this repo; the notebook downloads it with the `datasets` library.

## Method
- Fit and tune on train and validation only; **the test set was evaluated once, at the end.**
- Turkish-aware lowercasing (`I` -> `ı`, `İ` -> `i`), because Python's `str.lower()` follows English rules and would split words like `IŞIK` / `ışık`.
- TF-IDF on word unigrams and bigrams (`min_df=3`, sublinear term frequency), then multinomial logistic regression. The vectorizer is fitted on train only.
- Metrics: accuracy, macro-F1 (all five classes count equally) and within-one-star accuracy (a prediction at most one star away counts as acceptable).
- Regularization `C` chosen on validation macro-F1 from {0.3, 1, 3}; `C=1` won.

## Results

Test set (15,000 reviews):

| | Accuracy | Macro-F1 | Within one star |
|---|---|---|---|
| Baseline: always predict the most common class (4 stars) | 0.303 | 0.093 | - |
| TF-IDF + logistic regression | **0.629** | **0.596** | **0.927** |

Recall per true star rating on the test set: 1 star 67%, 2 stars 36%, 3 stars 52%, 4 stars 63%, 5 stars 78%.

![Test confusion matrix](images/test_confusion_matrix.png)

Most errors are between neighboring ratings (4 vs 5 stars is the largest confusion). Two-star reviews are the hardest class, which fits intuition: mixed reviews sit between the extremes.

### Experiments on the validation set

| Features | Accuracy | Macro-F1 | Within one star |
|---|---|---|---|
| Word 1-2 grams | 0.626 | 0.595 | 0.927 |
| + diacritic folding (ç->c, ğ->g, ı->i, ö->o, ş->s, ü->u) | 0.630 | 0.599 | 0.930 |
| Character 2-5 grams + folding | 0.627 | 0.596 | 0.926 |

Differences of about 0.4 points are within the noise expected for 15,000 reviews, so **none of these changes is a clear improvement.** Folding was kept because it was marginally better and costs nothing. My hypothesis that spelling variants (`güzel` / `guzel`) were holding the model back was not clearly supported.

### What the model learned
Highest-weight words per class (from the first model, before folding):
- 1 star: iade (return), almayın (don't buy), berbat (awful), kalitesiz (low quality), çöp (trash)
- 3 stars: ama, fakat, biraz, ancak, orta, idare (hedging and contrast words)
- 5 stars: harika, mükemmel, süper, teşekkürler, muhteşem

The 3-star list shows the model picked up the language of mixed reviews. The word lists also showed spelling variants learned as separate words (`guzel`, `begendim`, `degil`), which motivated the folding experiment.

### Error analysis
Reading misclassified reviews (e.g. true 5 stars predicted 1-2, true 1 star predicted 4-5) showed four kinds of errors:
1. **Label noise:** clearly negative text with a 5-star rating, and clearly positive text with 1 star. The model is right and the label is wrong, so these cap the achievable accuracy.
2. **Spelling variation:** reviews written without Turkish characters or with `ı`/`i` swapped contain words missing from the vocabulary.
3. **Meaning not captured by word counts:** negation and phrases such as "so quiet that I can't tell it works" (praise) contain words the model treats as negative.
4. **Irony:** sarcastic praise of a bad product is read as positive.

## Limitations
- Star ratings are a noisy proxy for sentiment (see label noise above).
- A bag-of-words model cannot represent negation, irony or word order beyond bigrams.
- The dataset card reports about 0.66 accuracy and 0.64 F1 on test for a fine-tuned BERTurk model. I do not know the exact setup, so this is a reference point only; I make no claim of matching or beating it, and I did not fine-tune a transformer.
- Single train/validation/test split, no confidence intervals; only reviews from two Turkish marketplaces.

## Run
```
conda create -n nlp python=3.12
conda activate nlp
pip install -r requirements.txt
jupyter notebook analysis_model.ipynb
```
