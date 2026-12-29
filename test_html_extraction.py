
from network_security.components.url_feature_extractor import URLFeatureExtractor


def main():

    url = "https://example.com"

    extractor = URLFeatureExtractor(url)

    print("\n1. Basic URL Features")
    print(extractor.extract_basic_features())

    print("\n2. HTML Features")
    print(extractor.extract_html_features())

    print("\n3. Form Features")
    print(extractor.extract_form_features())

    print("\n4. Additional HTML Features")
    print(extractor.extract_additional_html_features())

    print("\n5. Fetch Status")
    print("HTML fetched:", extractor._html is not None)
    print("Fetch attempted:", extractor._fetch_attempted)


if __name__ == "__main__":
    main()
