"""
SmartBus UPSI — Chatbot Intent Classifier Training
Phase 3, Step 3.2: Train multilingual intent classifier using TF-IDF + SVM

Input:  data/chatbot/intents.json
Output: models/intent_classifier.pkl
        models/intent_metrics.json
        notebooks/confusion_matrix.png
"""

import json
import os
import re
import sys
import joblib
import numpy as np

# Ensure stdout handles utf-8 on Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def load_dataset(intents_path: str = 'data/chatbot/intents.json'):
    with open(intents_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    texts = []
    labels = []
    
    for item in data.get('intents', []):
        tag = item['tag']
        for p in item.get('patterns', []):
            # Clean pattern string and normalize
            cleaned = p.strip()
            if cleaned:
                texts.append(cleaned)
                labels.append(tag)
                
    return texts, labels

def train_chatbot_classifier(intents_path: str = 'data/chatbot/intents.json',
                             model_path: str = 'models/intent_classifier.pkl'):
    print("=" * 60)
    print("SMARTBUS AI — CHATBOT INTENT CLASSIFIER TRAINING")
    print("=" * 60)
    
    texts, labels = load_dataset(intents_path)
    print(f"\n[DATA] Loaded {len(texts)} training patterns across {len(set(labels))} intent classes.")
    
    # Text pipeline: Character n-grams are robust to spelling variations & multi-lingual terms (EN, CN, MS)
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(2, 4),
            sublinear_tf=True,
            min_df=1
        )),
        ('svm', SVC(
            kernel='linear',
            probability=True,
            C=1.2,
            random_state=42
        ))
    ])
    
    # 5-Fold Stratified Cross Validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, texts, labels, cv=cv, scoring='accuracy')
    print(f"\n[EVAL] 5-Fold Cross Validation Accuracy: {scores.mean():.2%} (+/- {scores.std():.2%})")
    
    # Out-of-fold predictions for confusion matrix
    y_pred = cross_val_predict(pipeline, texts, labels, cv=cv)
    acc = accuracy_score(labels, y_pred)
    report_dict = classification_report(labels, y_pred, output_dict=True, zero_division=0)
    
    print("\n[REPORT] Classification Report Summary:")
    for tag in sorted(list(set(labels))):
        prec = report_dict[tag]['precision']
        rec = report_dict[tag]['recall']
        f1 = report_dict[tag]['f1-score']
        print(f"   [{tag:<15}] Precision: {prec:.2f} | Recall: {rec:.2f} | F1: {f1:.2f}")
        
    # Generate and save Confusion Matrix Plot
    os.makedirs('notebooks', exist_ok=True)
    cm = confusion_matrix(labels, y_pred, labels=sorted(list(set(labels))))
    fig, ax = plt.subplots(figsize=(10, 8))
    cax = ax.matshow(cm, cmap=plt.cm.Blues, alpha=0.8)
    fig.colorbar(cax)
    tags = sorted(list(set(labels)))
    ax.set_xticks(range(len(tags)))
    ax.set_yticks(range(len(tags)))
    ax.set_xticklabels(tags, rotation=45, ha='left')
    ax.set_yticklabels(tags)
    for i in range(len(tags)):
        for j in range(len(tags)):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'Intent Classification Confusion Matrix (Acc: {acc:.2%})', pad=20)
    plt.tight_layout()
    plt.savefig('notebooks/confusion_matrix.png', dpi=150)
    plt.close()
    print("\n[SUCCESS] Saved confusion matrix to notebooks/confusion_matrix.png")
    
    # Fit on all training data
    pipeline.fit(texts, labels)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"[SUCCESS] Saved trained classifier to {model_path}")
    
    # Save metrics for thesis
    metrics_path = model_path.replace('.pkl', '_metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump({
            "overall_accuracy": round(acc, 4),
            "cv_mean_accuracy": round(scores.mean(), 4),
            "cv_std": round(scores.std(), 4),
            "classification_report": report_dict
        }, f, indent=2)
    print(f"[SUCCESS] Saved metrics to {metrics_path}")
    
    return pipeline

if __name__ == '__main__':
    train_chatbot_classifier()
