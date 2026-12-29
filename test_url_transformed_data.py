
import numpy as np

X_train = np.load(
    "artifact/url_data_transformation/X_train.npy"
)

X_test = np.load(
    "artifact/url_data_transformation/X_test.npy"
)

y_train = np.load(
    "artifact/url_data_transformation/y_train.npy"
)

y_test = np.load(
    "artifact/url_data_transformation/y_test.npy"
)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("\nNaN in training:", np.isnan(X_train).sum())
print("NaN in testing:", np.isnan(X_test).sum())

print("\nInfinite values in training:", np.isinf(X_train).sum())
print("Infinite values in testing:", np.isinf(X_test).sum())

print("\nTraining label distribution:")
print(np.unique(y_train, return_counts=True))

print("\nTesting label distribution:")
print(np.unique(y_test, return_counts=True))
