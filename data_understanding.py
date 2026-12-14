import pandas as pd

df = pd.read_csv(
    "data/stock_data.csv",
    header=[0,1],
    index_col=0
)

print("shape:",df.shape)
print("columns:",df.columns)
print("1st 5 rows:\n",df.head())
print("missing values:\n",df.isnull().sum())
print("duplicated rows:",df.duplicated().sum())
print("statistics:\n",df.describe())
print("info:\n",df.info())
print("data types:\n",df.dtypes)