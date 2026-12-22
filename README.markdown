# BERT Depression Classification

Code for our AIHW 2025 paper on classifying depression severity (minimum, mild, moderate, severe) from Reddit posts with BERT, and explaining the predictions with SHAP.

> **Correction (December 2026).** The earlier version of this code augmented the data before the train/test split, so versions of the same post appeared in both sets and the scores were inflated. It also computed token attributions with Integrated Gradients (`transformers-interpret`) instead of SHAP values. Both are fixed. Please do not use results from the earlier version.

## Dataset
The script reads `data/Reddit_depression_dataset.csv`: 3,553 Reddit posts, each labelled with a depression severity level.

| Label | Posts |
|---|---|
| minimum | 2,587 |
| moderate | 394 |
| mild | 290 |
| severe | 282 |

Columns: `text` (post content) and `label` (`minimum`, `mild`, `moderate` or `severe`). The classes are heavily imbalanced, which is why the pipeline uses augmentation, class weights and focal loss.

## Method
1. **Clean** the posts: remove URLs, mentions and hashtags, convert emojis to text, lowercase.
2. **Split** the original posts into training, validation and test sets (stratified; posts with identical text always stay in the same set).
3. **Augment** the minority classes of the training set only, with WordNet synonyms (`nlpaug`).
4. **Fine-tune** `bert-base-uncased` with focal loss and class weights for 7 epochs. The best epoch is chosen by macro-F1 on the validation set.
5. **Evaluate** once on the untouched test set.
6. **Explain** every test post with SHAP (`shap` partition explainer with a text masker).

## Installation
Tested with Python 3.11 and an NVIDIA GPU.
```bash
git clone https://github.com/TechieTripathi/bert-depression-classification.git
cd bert-depression-classification
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```
The WordNet data and the BERT model are downloaded on the first run.

## Usage
```bash
# Quick check that everything runs (results are meaningless)
python bert_depression_classification.py --smoke

# Main run, and two more seeds to see how much results vary
python bert_depression_classification.py --seed 42
python bert_depression_classification.py --seed 1
python bert_depression_classification.py --seed 2

# Control: reproduces the earlier, flawed protocol to measure the effect of leakage
python bert_depression_classification.py --leaky-control

# SHAP values for the test set, then the figures (needs all four runs above)
python explain.py seed42
python figures.py figures
```

Each run writes a folder (`seed42/`, `leaky_control/`, ...) with `metrics.json`, `test_probs.npy`, `test.csv`, `alerts.log` (severe predictions with confidence above 0.90, for human review) and the trained `model/`. `explain.py` adds `shap_words.csv`.

## Intended use
This is research code. It is not a diagnostic tool and is not suitable for screening individuals.

## Contact
For questions or issues, please open a GitHub issue or contact [vishnutripathi.ai@gmail.com].