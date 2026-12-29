
from network_security.components.url_feature_extractor import (
    URLFeatureExtractor
)

sample_urls = [
    "https://www.google.com",
    "http://secure-login-paypal.example.com/verify?id=12345",
    "https://192.168.1.1/login",
    "http://example.com/account@verify"
]

for url in sample_urls:

    print("\nURL:", url)

    extractor = URLFeatureExtractor(url)

    features = extractor.extract_url_features()

    for feature, value in features.items():
        print(f"{feature}: {value}")
