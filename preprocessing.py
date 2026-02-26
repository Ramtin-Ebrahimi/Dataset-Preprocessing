# Import Library and Read a Dataset
# Import Library
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt 
import seaborn as sns

# Read a Dataset
df = pd.read_csv('loans.csv', index_col = 'client_id')
print(df)
print(100 * '-')

#----------------------------------
# Exploration of the Dataset
print('\nShape : ')
print(df.shape)
print('\n**********')
print('Columns : ')
print(df.columns)
print('\n**********')
print('DTypes : ')
print(df.dtypes)
print('\n**********')
print('Info : ')
print(df.info())
print('\n**********')
print('Describe : ')
print(df.describe())
print('\n**********')
print('Describe : ')
print(df.describe(exclude = [np.number]))
print('\n**********')
print('NUnique : ')
print(df.nunique())
print('\n**********')
print('Value Counts : ')
print(df['loan_type'].value_counts())
print('\n**********')
print('Isnull Sum : ')
print(df.isnull().sum())

#----------------------------------
# Convert Data Types
print(df.dtypes)
print('\n**********')

df['repaid'] = df['repaid'].astype('category')
df['loan_type'] = df['loan_type'].astype('category')
df['loan_start'] = pd.to_datetime(df['loan_start'])
df['loan_end'] = pd.to_datetime(df['loan_end'])
print(df.dtypes)
print(100 * '-')

#----------------------------------
# Handling Missing Values
# Check Null Values => (NaN, None, "", '?')
print(df.isnull().sum())
print('\n**********')

# Select Features By "select_dtypes" Method
df_numeric_features = df.select_dtypes(include = ['number'])
print(f'Numeric Features :\n{df_numeric_features}\n')

df_category_features = df.select_dtypes(include = ['category'])
print(f'Categorical Features :\n{df_category_features}\n')

df_datetime_features = df.select_dtypes(include = ['datetime'])
print(f'DataTime Features :\n{df_datetime_features}\n')

df_object_features = df.select_dtypes(include = ['object'])
print(f'Object Features :\n{df_object_features}\n')
print(100 * '-')

# Fill Missing Values By SimpleImputer Class
from sklearn.impute import SimpleImputer
imputer1 = SimpleImputer(strategy = 'mean')   # strategy = 'mean' | 'median' | most_frequent | 'constant', fill_value = 50
df_numeric_features = pd.DataFrame(imputer1.fit_transform(df_numeric_features), columns = df_numeric_features.columns)
print(df_numeric_features)

print('\n**********')

imputer2 = SimpleImputer(strategy = 'most_frequent')
df_category_features = pd.DataFrame(imputer2.fit_transform(df_category_features), columns = df_category_features.columns)
print(df_category_features)
print(100 * '-')

# Fill Missing Values By Mode Class
most_frequent_date = df_datetime_features['loan_start'].mode()[0]
df_datetime_features['loan_start'] = df_datetime_features['loan_start'].fillna(most_frequent_date)

most_frequent_date = df_datetime_features['loan_end'].mode()[0]
df_datetime_features['loan_end'] = df_datetime_features['loan_end'].fillna(most_frequent_date)

# Concatenation of All DataFrames
df_numeric_features.reset_index(drop = True, inplace = True)
df_category_features.reset_index(drop = True, inplace = True)
df_datetime_features.reset_index(drop = True, inplace = True)

df = pd.concat([df_numeric_features, df_category_features, df_datetime_features], axis = 1)
print(df)
print(100 * '-')

#----------------------------------
# Handling Outlier Values
# Outliers Detection
# By IQR
def find_outliers(column):
    Q1 = column.quantile(.25)
    Q3 = column.quantile(.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 - 1.5 * IQR
    return column[(column < lower_bound) | (column > upper_bound)]

for i, column in enumerate(df_numeric_features.columns):
    outliers = find_outliers(df_numeric_features[column])
    if(outliers.size > 0):
        print(f'Outliers - {column} : \n{outliers}')
print('\n**********')

# By Zscore
import scipy.stats as stats
df['zscore_rate'] = stats.zscore(df['rate'])
df['zscore_loan_amount'] = stats.zscore(df['loan_amount'])
print(df)

print('\n**********')

outliers = df[(df['zscore_rate'] < -3) | (df['zscore_rate'] > 3) | (df['zscore_loan_amount'] < -3) | (df['zscore_loan_amount'] > 3)]
print(outliers)
print('\n**********')

# Show Box Plot For Outliers
df['loan_amount'].plot(kind = 'box')
plt.show()

df['rate'].plot(kind = 'box')
plt.show()

# Drop Records Containing Outliers
df = df[(df['zscore_rate'] > -3) & (df['zscore_rate'] < 3) & (df['zscore_loan_amount'] > -3) & (df['zscore_loan_amount'] < 3)]
print(df.shape)

print('\n**********')

df = df.drop(['zscore_rate', 'zscore_loan_amount'], axis = 1)
print(df)
print(100 * '-')

#----------------------------------
# Transformation and Column Distributions and Skew
df['Log_Rate'] = np.log(df['rate'])
df['Sqrt_Rate'] = np.sqrt(df['rate'])
print(df)

print('\n**********')

from scipy.stats import skew
print(f'Rate Skewness : {skew(df['rate'])}')
print(f'Log Rate Skewness : {skew(df['Log_Rate'])}')
print(f'Sqrt Rate Skewness : {skew(df['Sqrt_Rate'])}')

print('\n**********')

fig, axes = plt.subplots(1, 3, figsize = (15, 5))
sns.histplot(x = df['rate'], ax = axes[0])
sns.histplot(x = df['Log_Rate'], ax = axes[1])
sns.histplot(x = df['Sqrt_Rate'], ax = axes[2])
axes[0].set_title('Rate')
axes[1].set_title('Log_Rate')
axes[2].set_title('Sqrt_Rate')
plt.tight_layout()
plt.show()

print('\n**********')

print(f'Mean of Rate : {df["rate"].mean()}')
print(f'Mean of Log Rate : {df["Log_Rate"].mean()}')
print(f'Mean of Sqrt Rate : {df["Sqrt_Rate"].mean()}')

print('\n**********')

count = df['rate'].between(-.5, .5).sum()
print(f'Number of rate values between -.5 and .5 : {count}')
print(f'{count / df.shape[0]:0.2f}')

print('\n**********')

df = df.drop(columns=['rate', 'Log_Rate'])
df.rename(columns = {'Sqrt_Rate' : 'rate'}, inplace = True)
print(df)

print(100 * '-')

#----------------------------------
# Standardization
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
numeric_columns = df.select_dtypes(include = ['number']).columns
df[numeric_columns] = scaler.fit_transform(df[numeric_columns])
print(df)

print('\n**********')

from scipy.stats import skew
print(f'Rate Skewness : {skew(df['rate'])}')
print(f'Loan Amount Skewness : {skew(df['loan_amount'])}')

print('\n**********')

sns.histplot(df['rate'], bins = 30, kde = True)
plt.title('Histogarm of Rate')
plt.xlabel('Rate')
plt.ylabel('Freq')
plt.show()

print('\n**********')

sns.histplot(df['loan_amount'], bins = 30, kde = True)
plt.title('Histogarm of Rate')
plt.xlabel('Loan Amount')
plt.ylabel('Freq')
plt.show()

print(100 * '-')

#----------------------------------
# Normalization
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()

numeric_columns = df.select_dtypes(include = ['number']).columns
df[numeric_columns] = scaler.fit_transform(df[numeric_columns])
print(df)

print(100 * '-')

#----------------------------------
# Encoding Categorical Features
# Use get_dummies
df_dummies = pd.get_dummies(df, columns = ['loan_type'], prefix = 'LT', drop_first = False)
print(df_dummies)

print('\n**********')

# Use OneHotEncoder
from sklearn.preprocessing import OneHotEncoder
encoder = OneHotEncoder()

encoded_features = encoder.fit_transform(df[['loan_type']]).toarray()
encoded_df = pd.DataFrame(encoded_features, columns = encoder.get_feature_names_out(['loan_type']))
df_onehot = pd.concat([df.drop('loan_type', axis = 1), encoded_df], axis = 1)
print(df_onehot)

print('\n**********')

# Use LableEncoder
from sklearn.preprocessing import LabelEncoder

lable_encoder = LabelEncoder()
encoded_series = pd.Series(lable_encoder.fit_transform(df['loan_type']), name = 'loan_type_encoded')
encoded_series = encoded_series.reset_index(drop = True)
df = df.reset_index(drop = True)
df_lable = pd.concat([df.drop('loan_type', axis = 1), encoded_series], axis = 1)
print(df_lable)

print(100 * '-')

#----------------------------------
# Creating new Deried Features
df_loans = df
df_loans['loan_tenure'] = df_loans['loan_end'] - df_loans['loan_start']
print(df_loans)

print('\n**********')

print(df_loans.dtypes)

print('\n**********')

import datetime as dt
df_loans['loan_tenure'] =  df_loans['loan_tenure'].dt.days / 365
df_loans =  df_loans.drop(['loan_start', 'loan_end'], axis = 1)
print(df_loans)

print(100 * '-')

#----------------------------------
# Divide the data into Training and test data
df = df_loans
print(df)

print('\n**********')

from sklearn.model_selection import train_test_split
X = df.drop('loan_amount', axis = 1)
y = df['loan_amount']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = .2, train_size = .8, random_state = 0)
print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)