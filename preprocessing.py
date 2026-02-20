# Import Library
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt    

# ------------------------------------------------
# Section 1 : Read Dataset And Dataset Information
# Read Dataset
data = pd.read_csv('loans.csv')

# Dataset Information
print('Head : \n')
print(data.head())
print('Info : \n')
print(data.info())
print(100 * '*')
print('Type : \n')
print(data.dtypes)
print(100 * '*')
print('Tail : \n')
print(data.tail())
print(100 * '*')
print('Describe : \n')
print(data.describe())
print(100 * '*')
print('Index : \n')
print(data.index)
print(100 * '*')
print('Columns : \n')
print(data.columns)
print(100 * '*')
print('Sample : \n')
print(data.sample(5))
print(100 * '*')
print('Shape : \n')
print(data.shape)
print(100 * '*')

# ------------------------------------------------
# Section 2 : Find Missing Data And Processing Missing Data
# Find Missing Data
print('Is Null : \n')
print(data.isnull())
print(100 * '*')
print('Is Null Sum : \n')
print(data.isnull().sum())

# Processing Missing Data
data = data.fillna(value = {'client_id' : data['client_id'].mode()[0], 'loan_type' : data['loan_type'].mode()[0], 'loan_amount' : data['loan_amount'].mean(), 'repaid' : data['repaid'].mode()[0], 'loan_id' : data['loan_id'].mean(), 'loan_start' : data['loan_start'].mode()[0], 'loan_end' : data['loan_end'].mode()[0], 'rate' : data['rate'].mode()[0]})
print(100 * '*')

# ------------------------------------------------
# Section 3 : Find Outliers And Processing Outliers
# Find Outliers

# ------------------------------------------------
# Section 4 : Change Type Col
# Change Type Col
data['loan_start'] = pd.to_datetime(data['loan_start'])
data['loan_end'] = pd.to_datetime(data['loan_end'])
data.info()
print(100 * '*')

# ------------------------------------------------
# Section 5 : Scaling Of Numerical Variables
# Scaling Of Numerical Variables

# ------------------------------------------------
# Section 6 : Encoding Of Batch Variables
# Encoding Of Batch Variables
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
data = pd.get_dummies(data, columns = ['loan_type'])
data = pd.get_dummies(data, columns = ['repaid'])
print(data)
print(100 * '*')

# ------------------------------------------------
# Section 7 : Create A New Variable
# Create A New Variable
data['loan_interest'] = data['rate'] * data['loan_amount'] / 100
data['total_amount_paid'] = f'{(data['rate'] * data['loan_amount'] / 100) + data['loan_amount']}'
print(data)
print(100 * '*')

# ------------------------------------------------
# Section 8 : Splitting Data Into Training And Test Sets
# Splitting Data Into Training And Test Sets
import numpy as np 
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

np.random.seed(0)
X = [i for i in np.random.rand(len(data), 3)]
y = [i for i in range(len(data))]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = .255, random_state = 42)

num_samples = len(X_train)
batch_size = 30
num_iterations = num_samples // batch_size
num_epochs = 5

print(f'Num X Train : {num_samples}')
print(f'Batch Size : {batch_size}')
print(f'Num Iterations : {num_iterations}')
print(f'Num Epoch : {num_epochs}')

model = LinearRegression()
for epoch in range(num_epochs):
    print(100 * '*')
    print(f'Epoch {epoch + 1} / {num_epochs} : ')
    for iteration in range(num_iterations):
        batch_X = X_train[iteration * batch_size:(iteration + 1) * batch_size]
        batch_y = y_train[iteration * batch_size:(iteration + 1) * batch_size]
        model.fit(batch_X, batch_y)
        print(f'\tIteration_{iteration + 1} ====> Samples : {iteration * batch_size} To {(iteration + 1) * batch_size}')