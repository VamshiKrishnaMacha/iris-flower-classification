<p align="center"><img src="docs/portfolio-banner.svg" alt="Iris Flower Classification — project workflow" width="100%"></p>
<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-0f3452?style=for-the-badge">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit-learn-0f3452?style=for-the-badge">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-0f3452?style=for-the-badge">
</p>
<p align="center"><a href="#project-navigation"><img alt="Explore" src="https://img.shields.io/badge/EXPLORE-PROJECT-0f766e?style=for-the-badge"></a> <a href="#project-documentation"><img alt="Documentation" src="https://img.shields.io/badge/READ-DOCUMENTATION-2563eb?style=for-the-badge"></a> <a href="https://github.com/VamshiKrishnaMacha/iris-flower-classification/issues"><img alt="Issues" src="https://img.shields.io/badge/OPEN-ISSUES-334155?style=for-the-badge"></a></p>

## From problem to solution

<p align="center"><img src="assets/cinematic-storyboard.svg" width="100%" alt="Measure a flower. Predict its species. — conceptual three-stage walkthrough"></p>

### The problem

Species can share overlapping flower measurements, so a single measurement may be insufficient to distinguish them reliably.

### The solution

The notebook removes the identifier, encodes the species target and compares k-NN, SVM, decision tree and random forest models using 10-fold cross-validation. GridSearchCV explores neighbor counts 1–29.

### Understand the implementation

| Component | Technical explanation |
|---|---|
| **Features** | Sepal and petal length and width. |
| **Evaluation** | 70/30 train/test split, classification report, confusion matrix and cross-validation. |
| **Selection** | Grid search over k and random forest feature importance. |
| **Next** | Nested CV and scaling inside a Pipeline; avoid using the same folds for selection and final performance estimation. |

<p align="center"><a href="notebooks/iris_classification.ipynb"><img alt="Notebook" src="https://img.shields.io/badge/Notebook-0f766e?style=for-the-badge"></a> <a href="#results"><img alt="Historical results" src="https://img.shields.io/badge/Historical%20results-315ca8?style=for-the-badge"></a></p>

*Flower shapes and scatter points are illustrative, not the actual Iris measurements. Existing reported scores are not rerun.*

---

## Engineering case study

<p align="center"><img src="docs/capability-map.svg" alt="Supervised Learning Benchmark capability map" width="100%"></p>

A compact multiclass classification benchmark demonstrating the relationship between model complexity, inductive bias and experimental validation.

### Implementation evidence

| Competency | Repository evidence |
|---|---|
| **Feature representation** | Remove the identifier, encode species, use four morphological measurements. |
| **Model families** | k-nearest neighbors, CART decision tree, support vector classification, random forest. |
| **Selection protocol** | 10-fold cross-validation and grid search over neighbor counts 1–29. |
| **Diagnostics** | Accuracy, classification report, confusion matrix and random forest feature importance. |

### Validation and engineering roadmap

Previously documented 98% tuned CV accuracy is a historical notebook result, not a new benchmark. Hyperparameter selection and performance estimation on the same CV folds can be optimistic; nested CV or a locked test set is preferable. Add scaling within a Pipeline for distance-based models, stratified splits and fixed seeds for stochastic estimators.

### Technical competencies and search keywords

Multiclass Classification, Supervised Learning, k-Nearest Neighbors, Support Vector Machines, Decision Trees, Random Forest, Ensemble Learning, Hyperparameter Optimization, GridSearchCV, Cross-Validation, Confusion Matrix, Precision, Recall, F1-Score, Feature Importance, Statistical Generalization.

---

## Project navigation

150 samples · 4 features · 3 species.

The results below are previously documented notebook results; they have not been independently rerun in this documentation update.

[data](data/) · [notebooks](notebooks/) · [src](src/) · [tests](tests/) · [requirements.txt](requirements.txt) · [LICENSE](LICENSE)

```mermaid
flowchart LR
 A["Flower measurements"] --> B["Model comparison"] --> C["Species prediction"]
```

<details open><summary><b>Repository map — selected files</b></summary>

```text
├── data/
├── notebooks/
├── src/
├── tests/
├── requirements.txt
└── LICENSE
```
</details>

**Keywords:** Python · scikit-learn · pandas · Flower measurements · Model comparison · Species prediction

## Project documentation

# Iris Flower Classification 🌸

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-yellow)](https://pandas.pydata.org/)

> A comprehensive end-to-end machine learning pipeline for classifying Iris flower species using classical supervised learning algorithms.

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

## Project Overview

This project demonstrates the complete machine learning workflow—from exploratory data analysis to model evaluation—using the classic [Iris dataset](https://archive.ics.uci.edu/ml/datasets/iris). The goal is to classify Iris flowers into one of three species (*Iris setosa*, *Iris versicolor*, *Iris virginica*) based on four morphological features.

**Key Highlights:**
- Systematic comparison of 4 classification algorithms
- Hyperparameter tuning via `GridSearchCV`
- Cross-validation for robust performance estimation
- Feature importance analysis
- Interactive visualizations with Plotly

## Dataset

| Feature | Description |
|---------|-------------|
| `SepalLengthCm` | Length of the sepal in centimeters |
| `SepalWidthCm` | Width of the sepal in centimeters |
| `PetalLengthCm` | Length of the petal in centimeters |
| `PetalWidthCm` | Width of the petal in centimeters |
| `Species` | Target class: *Iris-setosa*, *Iris-versicolor*, *Iris-virginica* |

- **Samples:** 150 (50 per species)
- **Features:** 4 numeric
- **Classes:** 3 (balanced)

## Methodology

1. **Data Preprocessing**
   - Removed non-informative `Id` column
   - Label-encoded categorical target variable
   - 70/30 train-test split with `random_state=42` for reproducibility

2. **Model Selection**
   - Evaluated k-Nearest Neighbors, Decision Tree, Support Vector Machine, and Random Forest
   - 10-fold cross-validation for unbiased performance estimates

3. **Hyperparameter Tuning**
   - `GridSearchCV` on k-NN `n_neighbors` parameter (range: 1–30)

4. **Evaluation**
   - Accuracy, precision, recall, F1-score
   - Confusion matrix analysis
   - Feature importance (Random Forest)

## Results

<p align="center"><img src="docs/project-analysis.svg" alt="MODEL COMPARISON / IRIS" width="100%"></p>

*Reported cross-validation results from the existing project documentation; the chart does not represent a new experiment.*


### Model Comparison (10-Fold Cross-Validation)

| Model | CV Accuracy |
|-------|-------------|
| **k-NN (tuned, k=13)** | **98.00%** |
| SVM | 97.33% |
| k-NN (k=3) | 96.67% |
| Random Forest | 96.67% |
| Decision Tree | 96.00% |

### Test-Set Performance (k-NN k=3)

- **Accuracy:** 100.00%
- **Precision / Recall / F1:** 1.00 for all classes
- **Confusion Matrix:** Perfect classification (no misclassifications)

### Feature Importance

Random Forest analysis reveals that **petal dimensions** (length and width) are the most discriminative features for species classification, followed by sepal measurements.

## Installation

```bash
# Clone the repository
git clone https://github.com/VamshiKrishnaMacha/iris-flower-classification.git
cd iris-flower-classification

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Run the Analysis Notebook

```bash
jupyter notebook notebooks/iris_classification.ipynb
```

### Run Tests

```bash
python -m pytest tests/
```

## Project Structure

```
iris-flower-classification/
├── data/
│   └── iris.csv              # Dataset
├── notebooks/
│   └── iris_classification.ipynb  # Main analysis notebook
├── src/
│   ├── __init__.py
│   ├── data_utils.py         # Data loading & preprocessing
│   ├── models.py            # Model training & tuning
│   └── evaluate.py          # Evaluation metrics & plots
├── tests/
│   └── test_models.py       # Unit tests
├── .github/
│   └── PULL_REQUEST_TEMPLATE.md
├── LICENSE
├── README.md
└── requirements.txt
```

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines.

## License

This project is licensed under the MIT License—see the [LICENSE](LICENSE) file for details.

---

**Author:** Vamshi Krishna Macha


