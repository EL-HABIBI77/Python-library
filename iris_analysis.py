import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load the Iris dataset from sklearn
iris = load_iris()

# Convert to a Pandas DataFrame
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)

# Add the species (target) column
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# Display the first 5 rows
df.head()

# Show the first 5 rows
print(df.head())

# Show info about the dataset
print(df.info())

# Show missing values
print(df.isnull().sum())

# Check the structure (column names, data types, non-null counts)
print(df.info())

# Check for missing values in each column
print(df.isnull().sum())

# Get basic statistics (mean, std, min, max, etc.) for numeric columns
print(df.describe())

print(df.groupby("species").mean())

# 1. Line Chart - Sepal Length for the first 30 samples
plt.figure(figsize=(8,5))
plt.plot(df['sepal length (cm)'][:30], marker='o', linestyle='-', color='b')
plt.title("Sepal Length for First 30 Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.savefig("line_chart.png")  # saves chart as image


# 2. Bar Chart - Average Petal Length per Species
plt.figure(figsize=(8,5))
df.groupby("species")['petal length (cm)'].mean().plot(kind='bar', color=['r','g','b'])
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.savefig("bar_chart.png")


# 3. Histogram - Distribution of Sepal Width
plt.figure(figsize=(8,5))
plt.hist(df['sepal width (cm)'], bins=15, color='purple', edgecolor='black')
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.savefig("histogram.png")


# 4. Scatter Plot - Sepal Length vs Petal Length
plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species')
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.savefig("scatter_plot.png")

# Observations:
# 1. Line Chart (Sepal Length for First 30 Samples)
#    - Sepal length varies across the first 30 flowers.
#    - Some values remain stable, but there are noticeable fluctuations.
# 2. Bar Chart (Average Petal Length per Species)
#    - Setosa has the smallest average petal length.
#    - Versicolor has medium-sized petals.
#    - Virginica has the largest petals on average.
#    - Petal length is a strong feature for distinguishing species.
# 3. Histogram (Distribution of Sepal Width)
#    - Most flowers have sepal widths between 2.5 cm and 3.5 cm.
#    - The distribution is roughly bell-shaped but slightly skewed.
#    - Very few flowers have extremely small or large sepal widths.
# 4. Scatter Plot (Sepal Length vs Petal Length)
#    - Three distinct clusters appear, one for each species.
#    - Setosa is clearly separated with smaller petals.
#    - Virginica has the largest sepal and petal lengths.
#    - Versicolor lies between the two.
#    - Sepal length and petal length are good features for classification.