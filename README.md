# SMS Spam Detection using Support Vector Machine (SVM)

## Project Overview
This project uses Machine Learning to classify SMS messages as either **Spam** or **Ham (Not Spam)** using the Support Vector Machine (SVM) algorithm.

The model analyzes message text and predicts whether a message is unwanted spam or a legitimate message.

## Dataset
- Dataset: `spam.csv`
- Total messages: 5,572
- Ham messages: 4,825 (86.59%)
- Spam messages: 747 (13.41%)
- Target column: `Category`
- Text column: `Message`

## Technologies Used
- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TF-IDF Vectorization
- Support Vector Machine (SVC)

## Machine Learning Workflow
1. Importing required libraries
2. Loading the dataset
3. Exploring the dataset
4. Data preprocessing
5. Encoding target labels (Ham = 0, Spam = 1)
6. Converting text into numerical features using TF-IDF
7. Splitting data into training and testing sets
8. Training the SVC model
9. Evaluating model performance

## Model Performance

The Support Vector Classifier achieved approximately **99% accuracy** on the test dataset.

### Confusion Matrix

| Actual / Predicted | Ham (0) | Spam (1) |
|---|---:|---:|
| Ham (0) | 965 | 1 |
| Spam (1) | 9 | 140 |

### Spam Classification Results

- Precision: 0.99
- Recall: 0.94
- F1-Score: 0.97

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/Mohamedwali1000/SVC-Spam-Detection.git
```

### 2. Open the project folder

```bash
cd SVC-Spam-Detection
```

### 3. Install required libraries

```bash
pip install pandas matplotlib seaborn scikit-learn
```

### 4. Run the Python file

```bash
python svc.py
```

## Project Structure

```text
SVC-Spam-Detection/
│
├── spam.csv
├── svc.py
└── README.md
```

## Conclusion

This project demonstrates how Support Vector Machine and TF-IDF can be used for SMS spam detection.

The model achieved approximately 99% test accuracy and demonstrated strong performance in identifying spam messages.

---

**Author:** Mohamedwali Hassan Abdirahman

**GitHub:** [Mohamedwali1000](https://github.com/Mohamedwali1000)
