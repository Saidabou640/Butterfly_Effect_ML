\# The Butterfly Effect in Machine Learning



\## Overview



This project investigates how small changes in input features can affect the predictions and robustness of machine learning classifiers.



Three machine learning algorithms are compared across four datasets. The experiments examine baseline performance, input perturbations, harmful and beneficial prediction changes, decision-threshold sensitivity, and prediction-margin sensitivity.



\## Research Objectives



\- Evaluate baseline classification performance.

\- Investigate sensitivity to input perturbations.

\- Measure robust accuracy.

\- Distinguish harmful and beneficial prediction flips.

\- Analyze decision-threshold sensitivity.

\- Examine the relationship between prediction margins and robustness.



\## Datasets



Four datasets are used:



\- Linear

\- Two Moons

\- Circles

\- Breast Cancer



The datasets are divided into stratified training and testing sets (80/20).



\## Machine Learning Models



\- Perceptron

\- Support Vector Machine (RBF kernel)

\- Multi-Layer Perceptron (MLP)



\## Experimental Methodology



Perturbation magnitudes:



`0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5`



The experiments evaluate:



\- Robust accuracy

\- Harmful flip rate

\- Beneficial flip rate

\- Total prediction flip rate

\- Decision-threshold sensitivity

\- Margin sensitivity across five groups



\## Baseline Results



| Dataset | Perceptron | SVM | MLP |

|---|---:|---:|---:|

| Linear | 98.5% | 99.0% | 99.5% |

| Two Moons | 89.5% | 100% | 100% |

| Circles | 47.5% | 99.5% | 99.5% |

| Breast Cancer | 95.61% | 98.25% | 96.49% |



The results demonstrate that model performance depends strongly on dataset characteristics. In particular, the Perceptron performs poorly on the nonlinear Circles dataset compared with SVM and MLP.



\## Repository Structure



\- `data/` — datasets

\- `src/` — Python experiment scripts

\- `results/` — experimental results

\- `figures/` — visualizations

\- `report/` — results and discussion



\## Installation



Clone the repository:



```bash

git clone https://github.com/Saidabou640/Butterfly\_Effect\_ML.git

cd Butterfly\_Effect\_ML

```



Install dependencies:



```bash

pip install -r requirements.txt

```



\## Technologies



Python, NumPy, Pandas, Scikit-learn, Matplotlib, and SciPy.



\## Limitations



The experiments cover a limited number of datasets and classifiers. Results may depend on data splits, model configurations, and perturbation settings.



\## Author



\*\*Saida Bouklal\*\*



Information and Computational Science  

Xidian University



GitHub: https://github.com/Saidabou640

