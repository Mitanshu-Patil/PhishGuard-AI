
from network_security.components.url_data_transformation import (
    URLDataTransformation
)

transformation = URLDataTransformation()

result = transformation.initiate_data_transformation()

print("\nTransformation Result:")
print(result)
