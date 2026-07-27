# Assignment 6 — Weather Condition Classification using SVM and Open-Meteo API

## Objective
To classify weather conditions as **Warm** or **Cool** based on live
meteorological observations (temperature, humidity, surface pressure, wind
speed) collected from the Open-Meteo API, using a Support Vector Machine
(SVM) classifier with an RBF kernel.

## API Documentation
- Open-Meteo Forecast API: https://open-meteo.com/
- Docs: https://open-meteo.com/en/docs
- Example request used in this project:
  ```
  https://api.open-meteo.com/v1/forecast?latitude=28.6139&longitude=77.2090&hourly=temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m&forecast_days=7
  ```
  Data was pulled for 5 Indian cities (Delhi, Mumbai, Bengaluru, Shimla,
  Leh) covering 7 days of hourly forecasts each, to get a healthy mix of
  both warm and cool readings.

## Libraries Used
- `requests` — calling the Open-Meteo REST API
- `pandas`, `numpy` — data handling
- `scikit-learn` — `train_test_split`, `StandardScaler`, `LabelEncoder`,
  `SVC`, evaluation metrics
- `matplotlib`, `seaborn` — confusion matrix visualization

## Methodology
1. **Data Collection** — Hourly `temperature_2m`, `relative_humidity_2m`,
   `surface_pressure`, and `wind_speed_10m` were fetched for each city via
   the Open-Meteo `/v1/forecast` endpoint and combined into a single
   Pandas DataFrame.
2. **Target Engineering** — A `Weather_Class` column was derived from
   temperature: `Warm` if Temperature ≥ 25°C, else `Cool`.
3. **Preprocessing** — Checked for missing values (none found), dropped
   non-predictive columns (`time`, `City`), label-encoded the target,
   split the data 80/20 (stratified) into train/test sets, and
   standardized the four numeric features with `StandardScaler`.
4. **Model Development** — Trained an `SVC(kernel="rbf")` classifier on the
   scaled training features and generated predictions on the test set.
5. **Evaluation** — Computed Accuracy, Precision, Recall, F1-Score, and a
   Confusion Matrix on the test set.

## Results
| Metric    | Score  |
|-----------|--------|
| Accuracy  | 0.9881 |
| Precision | 0.9872 |
| Recall    | 0.9872 |
| F1-Score  | 0.9872 |

**Confusion Matrix (rows = actual, cols = predicted):**

|            | Predicted Cool | Predicted Warm |
|------------|:--------------:|:--------------:|
| **Actual Cool** | 89 | 1 |
| **Actual Warm** | 1  | 77 |

**Observations:**
1. The RBF-kernel SVM separates the two classes almost perfectly (~99%
   accuracy), which is expected since temperature — the feature the label
   was derived from — is itself one of the model inputs.
2. Both classes have high, balanced precision and recall, so the model
   isn't biased toward predicting one class more than the other.
3. Humidity and wind speed contribute additional (if secondary) signal,
   which is why the SVM isn't a perfect 100% classifier despite temperature
   alone almost determining the label.

## Conclusion
This project built an end-to-end pipeline that collects live meteorological
data from the Open-Meteo API, engineers a binary `Weather_Class` label from
temperature, and trains a Support Vector Machine with an RBF kernel to
classify observations as Warm or Cool. The model achieved close to 99%
accuracy, with precision, recall and F1-score all similarly high, showing
that the four chosen features (temperature, humidity, pressure, wind speed)
carry enough information to separate the two classes reliably.

Feature scaling is essential for SVM because the algorithm's decision
boundary depends on distances (and dot products, via the kernel) between
data points. Without standardization, a feature like pressure (~1000 hPa)
would dominate the distance calculation purely due to its larger numeric
scale compared to, say, wind speed (~0-20 km/h), distorting the margin the
SVM tries to maximize.

One advantage of SVM is that it works well when classes are not perfectly
linearly separable, since kernels like RBF map the data into a
higher-dimensional space where a clean margin can be found. One limitation
is that SVM does not scale well to very large datasets, since training time
and memory grow rapidly with the number of samples, and it also requires
careful tuning of hyperparameters like `C` and `gamma` to avoid overfitting
or underfitting.

## How to Run
```bash
pip install requests pandas numpy scikit-learn matplotlib seaborn
jupyter notebook Assignment-6.ipynb
```
Running all cells will fetch live data from Open-Meteo, retrain the model,
and reproduce the results above (exact metrics may vary slightly day to day
since the underlying weather data changes).
