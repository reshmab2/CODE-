# CODE-
FDS 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score
from scipy.stats import norm

np.random.seed(42)

# =========================================
# EXP 1 - TRAFFIC CORRELATION
# =========================================
print("\nEXP 1: Traffic Correlation")

data = np.random.randint(10, 200, (50, 5))
features = ["Vehicle_Count", "Speed", "Signal_Time", "Road_Capacity", "Density"]

corr = np.corrcoef(data, rowvar=False)

plt.imshow(corr)
plt.colorbar()
plt.xticks(range(5), features)
plt.yticks(range(5), features)
plt.title("Traffic Heatmap")
plt.show()

# =========================================
# EXP 2 - CONGESTION PREDICTION
# =========================================
print("\nEXP 2: Congestion Prediction")

df = pd.DataFrame(np.random.rand(200, 5))
df["Congestion"] = np.random.randint(0, 2, 200)

X = df.iloc[:, :-1]
y = df["Congestion"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# =========================================
# EXP 3 - TRAFFIC TREND
# =========================================
print("\nEXP 3: Traffic Trend")

hours = np.arange(1, 25)
traffic = hours * 50 + np.random.randint(-100, 100, 24)

model = LinearRegression()
model.fit(hours.reshape(-1,1), traffic)

plt.scatter(hours, traffic)
plt.plot(hours, model.predict(hours.reshape(-1,1)))
plt.title("Traffic Flow Trend")
plt.show()

# =========================================
# EXP 4 - VEHICLE SAMPLING
# =========================================
print("\nEXP 4: Vehicle Sampling")

df = pd.DataFrame({
    "VehicleID": np.arange(1,101),
    "Type": np.random.choice(["Car","Bus","Bike"],100)
})

print(df.sample(frac=0.25))

# =========================================
# EXP 5 - Z TEST
# =========================================
print("\nEXP 5: Z-Test")

speed = np.random.normal(60, 10, 40)
z = (np.mean(speed) - 55) / (np.std(speed)/np.sqrt(40))

print("Z-score:", z)
print("Decision:", "Reject H0" if z > norm.ppf(0.95) else "Accept H0")

# =========================================
# EXP 6 - NUMPY OPERATIONS
# =========================================
print("\nEXP 6: Operations")

data = np.random.randint(50, 500, 12)
print("Mean:", np.mean(data))
print("Sum:", np.sum(data))

# =========================================
# EXP 7 - DATA CLEANING
# =========================================
print("\nEXP 7: Cleaning")

data = np.array([[10,20,np.nan],[30,40,50]])
data[np.isnan(data)] = np.nanmean(data)

print(data)

# =========================================
# EXP 8 - TRAFFIC ANALYSIS
# =========================================
print("\nEXP 8: Traffic Analysis")

flow = np.random.normal(100, 20, (100, 3))
print("Average Flow:", flow.mean(axis=0))

# =========================================
# EXP 9 - PATTERN ANALYSIS
# =========================================
print("\nEXP 9: Pattern Analysis")

data = np.random.randint(10,200,(10,5))
print("Avg:", data.mean(axis=0))

plt.imshow(np.corrcoef(data, rowvar=False))
plt.colorbar()
plt.show()

# =========================================
# EXP 10 - REVENUE (TOLL) ANALYSIS
# =========================================
print("\nEXP 10: Toll Revenue")

df = pd.DataFrame({
    "Vehicles": np.random.randint(1,10,50),
    "Toll": np.random.randint(50,200,50)
})

df["Revenue"] = df["Vehicles"] * df["Toll"]

print("Total Revenue:", df["Revenue"].sum())

plt.plot(df["Revenue"])
plt.title("Toll Revenue Trend")
plt.show()

print("\n✅ TRAFFIC PROJECT COMPLETED")

