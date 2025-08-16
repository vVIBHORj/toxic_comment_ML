
# 🧠 Toxic Comment Classification using BERT

This project aims to classify online comments into different categories of toxicity using a deep learning model based on **BERT (Bidirectional Encoder Representations from Transformers)**. It is inspired by the **Jigsaw Toxic Comment Classification Challenge**.

---

## 📁 Dataset

The dataset contains text comments labeled across the following 6 categories:

- **toxic**
- **severe_toxic**
- **obscene**
- **threat**
- **insult**
- **identity_hate**

Each comment can have multiple labels (multi-label classification).

---

## 📊 Project Workflow

The project follows a standard deep learning pipeline:

1. **Importing Libraries**
   - `pandas`, `numpy`, `matplotlib`, `seaborn` for data handling and visualization
   - `transformers`, `torch` for model building and training

2. **Exploratory Data Analysis (EDA)**
   - Distribution of each label
   - Length of comments
   - Word cloud visualization

3. **Preprocessing and Tokenization**
   - Minimal text cleaning
   - Tokenization using **`BertTokenizer`**
   - Padding/truncating input sequences to fixed length

4. **Model Definition**
   - Using `BertForSequenceClassification` from HuggingFace Transformers
   - Custom classifier head for multi-label classification

5. **Training**
   - Optimizer: `AdamW`
   - Scheduler: Linear learning rate scheduler with warm-up
   - Loss function: Binary Cross Entropy with Logits
   - Training and evaluation loops implemented with `torch.utils.data.DataLoader`

6. **Evaluation**
   - Loss curves over epochs
   - F1 score and classification report

7. **Testing**
   - Predicting on the test set
   - Formatting predictions for submission

---

## 🔧 Technologies Used

- Python 3.x
- PyTorch
- HuggingFace Transformers
- Scikit-learn
- Pandas / NumPy
- Matplotlib / Seaborn

---

## 🚀 Models Used

- **BERT Base Uncased** (`bert-base-uncased`)
  - Pretrained on large English corpus
  - Fine-tuned for multi-label toxic comment classification

---

## 📈 Results

- Achieved high accuracy and F1 score across all categories.
- Model shows good generalization on unseen data with minimal overfitting.

---



## 💡 Future Improvements

- Experiment with other transformer models like RoBERTa or XLNet.
- Implement early stopping and hyperparameter tuning.
- Deploy model as an API or web app.

---
