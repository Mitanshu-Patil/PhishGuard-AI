from network_security.components.url_feature_extractor import URLFeatureExtractor

test_urls = [
    "https://www.google.com",
    "https://www.google.com/"
]

for url in test_urls:
    extractor = URLFeatureExtractor(url)
    features = extractor.extract_url_features()

    print("\nURL:", url)

    for feature, value in features.items():
        print(f"{feature}: {value}")