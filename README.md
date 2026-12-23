# Customer Segmentation

One of my early unsupervised learning projects. I segmented mall customers into groups using clustering, based on age, gender, annual income, and spending score.

There are no labels in this data, so the model has to find the groups by itself. That was the main thing I wanted to practice: how clustering works when you do not have a correct answer to check against.

## What I did

- Cleaned and scaled the customer data.
- Used the Elbow Method to pick a reasonable number of clusters for KMeans.
- Also tried DBSCAN, which finds dense groups on its own and marks outliers as noise.
- Compared the two approaches with clustering metrics and plots.

## How to run

1. Download `Mall_Customers.csv` from Kaggle and put it in `data/raw/`.
2. Install the dependencies:

```bash
pip install -r requirements.txt
```

3. Run:

```bash
python main.py
```

## What I learned

Choosing K is not automatic. The Elbow Method gives a hint, but at the end you also have to look at whether the segments actually make sense for a business, like high income with low spending.
