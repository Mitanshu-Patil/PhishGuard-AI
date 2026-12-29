
import pandas as pd
import yaml

# Load raw dataset
df = pd.read_csv("data/raw/phisingData.csv")

# Capture column names and data types
schema = {
    "columns": {
        column: str(dtype)
        for column, dtype in df.dtypes.items()
    },
    "target_column": "label",
    "target_values": [0, 1]
}

# Create config directory if it does not exist
import os
os.makedirs("config", exist_ok=True)

# Save schema
with open("config/schema.yaml", "w") as file:
    yaml.safe_dump(
        schema,
        file,
        sort_keys=False
    )

print("Schema generated successfully!")
print("Total columns:", len(schema["columns"]))
