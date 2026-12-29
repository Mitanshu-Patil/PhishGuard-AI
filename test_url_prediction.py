
from network_security.components.url_prediction_pipeline import (
    URLPredictionPipeline
)


if __name__ == "__main__":

    pipeline = URLPredictionPipeline()

    test_urls = [
        "https://example.com",
        "http://secure-login-verify-example.com/account/update"
    ]

    for url in test_urls:

        prediction = pipeline.predict(url)

        print("\nURL:", url)
        print("Prediction:", prediction)
