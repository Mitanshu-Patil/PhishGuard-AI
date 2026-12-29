
import joblib
import pandas as pd

model = joblib.load(
    "artifact/url_model_trainer/final_url_pipeline.pkl"
)

classifier = model.named_steps["classifier"]
preprocessor = model.named_steps["preprocessor"]

feature_names = preprocessor.get_feature_names_out()
importance = classifier.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== TOP 30 MODEL FEATURES ==========")
print(importance_df.head(30).to_string(index=False))
