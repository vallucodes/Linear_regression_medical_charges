import pandas as pd
import plotly.express as px
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

medical_df = pd.read_csv('data/medical.csv')

print(medical_df)

# print(medical_df.describe())

sns.set_style('darkgrid')
matplotlib.rcParams['font.size'] = 14
matplotlib.rcParams['figure.figsize'] = (10, 6)
matplotlib.rcParams['figure.facecolor'] = "#863C3C00"

# print(medical_df.age.describe())

# Histogram of ages
fig = px.histogram(medical_df,
                   x='age',
                   marginal='box',
                   nbins=47,
                   title='Distribution of Age')
fig.update_layout(bargap=0.1)
fig.show()

# Histogram of bmi
fig = px.histogram(medical_df,
                   x='bmi',
                   marginal='box',
                   color_discrete_sequence=['red'],
                   title='Distribution of BMI (Body Mass Index)')
fig.update_layout(bargap=0.1)
fig.show()

# Histogram of charges, smokers vs non-smokers colored
fig = px.histogram(medical_df,
                   x='charges',
                   marginal='box',
                   color='smoker',
                   color_discrete_sequence=['green', 'grey'],
                   title='Annual Medical Charges')
fig.update_layout(bargap=0.1)
fig.show()

# Count persentage of smokers
yes = medical_df.smoker.value_counts().yes
no = medical_df.smoker.value_counts().no
print(yes / (yes + no))

# Histogram of smokers and sex colored
fig = px.histogram(medical_df, x='smoker', color='sex', title='Smoker')
fig.update_layout(bargap=0.1)
fig.show()

fig = px.scatter(medical_df,
                   x='age',
                   y='charges',
                   color='smoker',
                   hover_data=['sex'],
                   title='Age vs. Charges')
fig.update_traces(marker_size=10)
fig.show()

fig = px.scatter(medical_df,
                   x='smoker',
                   y='charges',
                   color='smoker',
                   hover_data=['sex'],
                   title='BMI vs. Charges')
fig.update_traces(marker_size=10)
fig.show()

fig = px.violin(medical_df, x='children', y='charges')
fig.show()

sns.barplot(data=medical_df, x="sex", y="charges")
plt.show()

sns.barplot(data=medical_df, x="region", y="charges")
plt.show()

sns.barplot(data=medical_df, x="smoker", y="charges")
plt.show()

# Correlations between charges and age, bmi, children
print(medical_df.charges.corr(medical_df.age))
print(medical_df.charges.corr(medical_df.bmi))
print(medical_df.charges.corr(medical_df.children))

# Correlation between charges and smokers
smoker_values = {'no': 0, 'yes': 1}
smoker_numeric = medical_df.smoker.map(smoker_values)
print(medical_df.charges.corr(smoker_numeric))

# Correlation heatmap
res = medical_df[['age', 'bmi', 'children', 'charges']].corr()
sns.heatmap(res, cmap='Reds', annot=True)
plt.title('Correlation Matrix')
plt.show()
