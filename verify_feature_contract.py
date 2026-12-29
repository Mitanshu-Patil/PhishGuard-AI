
import joblib
import pandas as pd

preprocessor = joblib.load(
    "artifact/data_transformation/preprocessor.pkl"
)

expected_features = list(preprocessor.feature_names_in_)

# Features currently produced by our extractor
current_features = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLD",
    "TLDLength",
    "NoOfSubDomain",
    "IsHTTPS",
    "HasTitle",
    "NoOfImage",
    "NoOfCSS",
    "NoOfJS",
    "HasPasswordField",
    "HasSubmitButton",
    "HasHiddenFields",
    "HasExternalFormSubmit",
    "HasFavicon",
    "HasDescription",
    "HasSocialNet",
    "HasCopyrightInfo",
    "NoOfiFrame",
    "NoOfPopup"
]

missing_features = [
    feature for feature in expected_features
    if feature not in current_features
]

extra_features = [
    feature for feature in current_features
    if feature not in expected_features
]

print("\nEXPECTED FEATURES:", len(expected_features))
print("CURRENT FEATURES:", len(current_features))

print("\nMISSING FEATURES:")
for feature in missing_features:
    print(feature)

print("\nEXTRA FEATURES:")
for feature in extra_features:
    print(feature)
