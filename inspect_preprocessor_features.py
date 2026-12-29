
import joblib

preprocessor = joblib.load(
    "artifact/data_transformation/preprocessor.pkl"
)

print("\nEXPECTED INPUT FEATURES")
print("=======================")

for index, feature in enumerate(
    preprocessor.feature_names_in_,
    start=1
):
    print(f"{index}. {feature}")

print("\nTotal input features:", len(preprocessor.feature_names_in_))
