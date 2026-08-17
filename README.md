# Topic 16: Telecom Churn Driver Discovery & Persona Profiler

## What's in this package

```
project/
├── data/
│   └── Telco-Customer-Churn.csv       # source dataset (7,043 customers)
├── Telecom_Churn_Persona_Profiler.ipynb   # full notebook (Phases 1-8)
├── pipeline.py                         # same pipeline as a plain script
├── models/
│   ├── decision_tree.pkl               # trained churn classifier
│   ├── kmeans.pkl                      # trained persona clustering model
│   ├── scaler.pkl                      # fitted StandardScaler
│   ├── label_encoders.pkl              # fitted LabelEncoders per column
│   └── metadata.json                   # feature list, accuracy, persona map, driver rankings
├── charts/                             # 10 EDA/result PNGs for your report
├── app/
│   └── app.py                          # Streamlit prototype
└── requirements.txt
```

## Results (from the actual dataset)

- **7,043 customers**, 0 duplicates, 11 blank `TotalCharges` values (all `tenure == 0`, filled with 0)
- **Decision Tree accuracy: 78.6%** on held-out test data
- **Top churn drivers** (by feature importance): Contract type (by far the largest), Online Security,
  tenure, Internet Service type, Monthly Charges
- **4 personas discovered** via K-Means, labeled from their actual cluster statistics (not guessed):

| Cluster | Persona | Avg Tenure | Avg Monthly $ | Churn Rate |
|---|---|---|---|---|
| 0 | Loyal Customers | 30.5 mo | $41.3 | 25.7% |
| 1 | Budget / New Customers | 30.4 mo | $21.8 | 7.4% |
| 2 | High-Risk Customers | 16.0 mo | $73.6 | 46.0% |
| 3 | Premium Loyal Customers | 55.9 mo | $92.3 | 15.5% |

## How to run it

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. (Optional) Re-run the full pipeline to regenerate the model/charts:
   ```
   python pipeline.py
   ```
3. Launch the prototype:
   ```
   streamlit run app/app.py
   ```

The app has three pages (sidebar): **Home**, **Predict Churn** (enter a customer's details, get a
churn prediction + probability + persona), and **Dashboard** (churn distribution, monthly charges,
persona sizes, top drivers).

## Notes for your report/presentation

- The `charts/` folder has all 10 PNGs already generated — drop them straight into your report or slides.
- `models/metadata.json` has the exact numbers (accuracy, driver importances, cluster stats) if you want
  to quote them precisely rather than re-deriving.
- Persona labels are derived programmatically from cluster stats (tenure, spend, churn rate) rather than
  hardcoded — if you rerun with different data or `n_clusters`, the labels will still make sense because
  the naming logic reacts to the actual numbers.
