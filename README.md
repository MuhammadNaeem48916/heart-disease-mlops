## Experiments

| Branch | Model | Recall | ROC-AUC | CV ROC-AUC |
|---|---|---|---|---|
| `experiment/logistic-baseline` | LogisticRegression | **0.939** | 0.883 | **0.849** ✅ |
| `experiment/random-forest` | RandomForestClassifier | 0.909 | 0.879 | 0.845 |
| `experiment/gradient-boosting` | GradientBoostingClassifier | **0.939** | **0.911** | 0.838 |
| `experiment/svm` | SVC (RBF kernel) | 0.909 | 0.869 | 0.833 |

**Winner: Logistic Regression** → merged to `main`

**Selection reasoning:**
- Equal recall to Gradient Boosting (0.939) — catches 93.9% of heart disease cases
- Highest CV ROC-AUC (0.849) — most consistent across unseen data
- Lowest variance (cv_std: 0.047) — most stable model
- Most interpretable — critical for medical domain and regulatory compliance