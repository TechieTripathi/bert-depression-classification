# BERT Depression Classification

This repository contains the implementation of a BERT-based model for detecting depression severity levels from text data, specifically Reddit posts. It is the code for our paper at AIHW 2025 (IEEE, Hyderabad). The model leverages BERT (Bidirectional Encoder Representations from Transformers) with a custom focal loss function to handle class imbalance, text augmentation for minority classes, and SHAP (SHapley Additive exPlanations) for model interpretability.

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Directory Structure](#directory-structure)
- [Results](#results)
- [Contact](#contact)

## Project Overview
This project implements a BERT-based classifier to predict four depression severity levels (minimum, mild, moderate, severe) from Reddit posts. The pipeline includes:
- **Data Preprocessing**: Cleaning text by removing URLs, mentions, hashtags, and converting emojis to text.
- **Text Augmentation**: Using `nlpaug` to augment minority classes to address class imbalance.
- **Model Training**: Fine-tuning a BERT model (`bert-base-uncased`) with a custom focal loss to handle imbalanced classes.
- **Evaluation**: Metrics including accuracy, precision, recall, F1-score, AUC-ROC, and precision-recall AUC.
- **Interpretability**: SHAP explanations to identify influential tokens in predictions.
- **High-Risk Alerts**: Flagging high-confidence severe cases for potential intervention.

The code is implemented in Python using PyTorch, Hugging Face Transformers, and SHAP for interpretability.

## Dataset
The script reads `data/Reddit_depression_dataset.csv`: 3,553 Reddit posts, each labelled with a depression severity level.

| Label | Posts |
|---|---|
| minimum | 2,587 |
| moderate | 394 |
| mild | 290 |
| severe | 282 |

Columns: `text` (post content) and `label` (`minimum`, `mild`, `moderate` or `severe`). The classes are heavily imbalanced, which is why the pipeline uses augmentation, class weights and focal loss.

## Features
- **Text Cleaning**: Removes URLs, mentions, hashtags, and converts emojis to text representations.
- **Data Augmentation**: Synonym-based augmentation for minority classes using WordNet.
- **Focal Loss**: Custom loss function to address class imbalance in depression severity classification.
- **Model Training**: Fine-tuned BERT model with balanced class weights and gradient accumulation.
- **Evaluation Metrics**: Comprehensive metrics including accuracy, precision, recall, F1-score (weighted and macro), AUC-ROC, and precision-recall AUC.
- **SHAP Interpretability**: Token-level and probability-based SHAP analysis for model transparency.
- **High-Risk Detection**: Alerts for high-confidence severe depression cases (confidence > 0.9).
- **Visualization**: Confusion matrix and SHAP summary plots for model evaluation and interpretability.

## Requirements
The following Python packages are required:
```plaintext
pandas
numpy
torch
transformers
transformers-interpret
scikit-learn
nlpaug
nltk
shap
matplotlib
seaborn
joblib
emoji
```

Optional (for GPU acceleration):
- CUDA-compatible GPU
- PyTorch with CUDA support

## Installation
1. Clone this repository:
   ```bash
   git clone https://github.com/TechieTripathi/bert-depression-classification.git
   cd bert-depression-classification
   ```
2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Download NLTK resources:
   ```python
   import nltk
   nltk.download('wordnet')
   nltk.download('omw-1.4')
   nltk.download('averaged_perceptron_tagger_eng')
   ```

## Usage
1. Run the main script:
   ```bash
   python bert_depression_classification.py
   ```
2. The script will:
   - Preprocess and augment the data.
   - Train the BERT model and save it to `bert_model/`.
   - Generate predictions and save them to `.npy` files.
   - Compute evaluation metrics and log them to `depression_detection.log`.
   - Generate a confusion matrix (`bert_confusion_matrix.png`).
   - Produce SHAP visualizations (`shap_bert_plot_*.html`, `shap_bert_annotated_*.png`, `shap_token_summary.png`, `shap_bert_summary.png`).
   - Log alerts for high-risk cases.

To load the trained model for inference:
```python
from transformers import BertForSequenceClassification, BertTokenizer
import torch
import numpy as np

# Load model and tokenizer
model = BertForSequenceClassification.from_pretrained('bert_model')
tokenizer = BertTokenizer.from_pretrained('bert_model')
model.eval()

# Example inference
text = ["I feel hopeless and tired all the time."]
encodings = tokenizer(text, max_length=128, padding=True, truncation=True, return_tensors='pt')
with torch.no_grad():
    outputs = model(**encodings)
    probs = torch.softmax(outputs.logits, dim=-1).numpy()
    preds = np.argmax(probs, axis=1)
print(probs, preds)
```

## Directory Structure
Only the script, `requirements.txt` and `data/` are in the repository; everything else below is written by the script when it runs.
```
bert-depression-classification/
├── bert_confusion_matrix.png      # Confusion matrix plot
├── bert_depression_classification.py  # Main script
├── bert_model/                    # Trained BERT model and tokenizer
├── bert_preds_test.npy            # Test set predictions
├── bert_preds_train.npy           # Training set predictions
├── bert_probs_test.npy            # Test set probabilities
├── bert_probs_train.npy           # Training set probabilities
├── data/                          # Dataset
│   └── Reddit_depression_dataset.csv
├── depression_detection.log       # Log file with metrics and alerts
├── label_encoder.pkl              # Label encoder for depression severity
├── results/                       # Training checkpoints
├── shap_bert_plot_*.html          # SHAP visualization HTML files
├── shap_bert_annotated_*.png      # Annotated SHAP plots
├── shap_bert_summary.png          # SHAP summary for BERT probabilities
├── shap_token_summary.png         # SHAP summary for important tokens
├── test_data.csv                  # Test dataset split
├── train_data.csv                 # Training dataset split
└── README.markdown                # This file
```

## Results
The results are reported in our AIHW 2025 paper. Running the script writes every metric (accuracy, weighted and macro precision/recall/F1, one-vs-rest AUC-ROC, per-class PR-AUC) to `depression_detection.log` and saves the confusion matrix to `bert_confusion_matrix.png`. The SHAP visualizations show which tokens drive each prediction.

<!-- ## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details. -->

<!-- ## Citation
If you use this code in your research, please cite our paper:
```
[Your Name(s)]. (2025). "BERT-Based Depression Severity Classification from Social Media Text." In *Proceedings of AIHW 2025 IEEE, Hyderabad*.
``` -->

## Contact
For questions or issues, please open a GitHub issue or contact [vishnutripathi.ai@gmail.com].