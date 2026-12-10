# Week 3 – Titanic Survival Prediction

This repository contains a machine-learning classification project comparing Logistic Regression and Random Forest on the Kaggle Titanic training dataset.

## Files
- `Week3_Titanic_Two_Models_Colab.ipynb` – Google Colab notebook.
- `Week3_Titanic_Two_Models.py` – Python source code.
- `Week3_Titanic_Final_Humanized_Report.docx` – final report with the supplied result screenshots included individually.

## Dataset
Download `train.csv` from the Kaggle Titanic competition data page:
https://www.kaggle.com/competitions/titanic/data

Upload `train.csv` when prompted by the notebook.

## Run in Google Colab
1. Open https://colab.research.google.com/.
2. Upload `Week3_Titanic_Two_Models_Colab.ipynb`.
3. Run cells from top to bottom.
4. Upload the Kaggle `train.csv` file when prompted.
5. Review the classification reports, confusion matrices and model comparison CSV.

## Models and features
- Logistic Regression
- Random Forest Classifier
- Features: `Pclass`, `Sex`, `Age`, `SibSp`, `Fare`
- Target: `Survived`
- Train/test split: 80% / 20%

## Results recorded from the supplied run
| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8045 | 0.7656 | 0.7101 | 0.7368 |
| Random Forest | 0.8101 | 0.7612 | 0.7391 | 0.7500 |

Random Forest had slightly higher accuracy, recall and F1-score in this run. Logistic Regression had slightly higher precision. Results are specific to the recorded split and are not a guarantee of performance on other data.

## Google Colab notebook link
https://colab.research.google.com/drive/1pdnkeIuPQ39vKvKUiMFWhCVinS4t4KIw#scrollTo=abe42000
