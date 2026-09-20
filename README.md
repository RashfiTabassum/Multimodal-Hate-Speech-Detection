# Multimodal Hate Speech Detection Pipeline

A multimodal machine learning system for detecting hate speech using both textual and visual information from social media-style data.

---

## Overview

This project implements an end-to-end multimodal hate speech classification pipeline that combines transformer-based text models with deep visual models. The system processes text and image inputs separately, evaluates individual model performance, and then applies late fusion to combine text and image predictions for improved classification.

The project focuses on binary classification: identifying whether a given post belongs to the **Hate** or **No Hate** class.

---

## Objective

The objective of this project is to improve hate speech detection by using both language and visual context. Many harmful online posts are not purely text-based; meaning can come from the combination of captions, memes, images, symbols, and visual tone. A text-only model may miss harmful intent embedded in images, while an image-only model may miss the linguistic context.

This multimodal approach is important in real-world content moderation systems, where platforms must detect harmful content more accurately and at scale. By combining text and image models, the system aims to create a more reliable classification pipeline for online safety applications.

---

## What the System Does

- Loads and preprocesses text and image data
- Cleans text by removing URLs, mentions, numbers, non-ASCII characters, and extra spaces
- Fine-tunes transformer-based text classifiers
- Trains image classification models using transfer learning
- Evaluates text models, image models, and ensemble models separately
- Combines text and image probabilities using weighted late fusion
- Searches different fusion weights to identify the best text-image balance
- Generates final predictions and creates a submission file

---

## Text Models

| Model | Responsibility |
| --- | --- |
| RoBERTa | General-purpose transformer model for text-based hate speech classification |
| HateBERT | Domain-specific BERT model trained on abusive/hate-related language |

---

## Image Models

| Model | Responsibility |
| --- | --- |
| EfficientNet-B7 | CNN-based visual feature extractor for hate/no-hate image classification |
| ViT-B/16 | Vision Transformer model for image-based classification |
| Image Ensemble | Averages probabilities from EfficientNet-B7 and ViT-B/16 |

---

## Fusion Strategy

The system uses late fusion by combining prediction probabilities from text and image models.

Tested fusion weights include:

| Text Weight | Image Weight |
| --- | --- |
| 0.5 | 0.5 |
| 0.7 | 0.3 |
| 0.8 | 0.2 |
| 0.9 | 0.1 |

The best validation result was achieved using:

```text
Text weight: 0.7
Image weight: 0.3
Macro F1: 0.7905
