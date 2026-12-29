
import sys

from network_security.exception import (
    NetworkSecurityException
)

try:

    number = 10
    result = number / 0

except Exception as e:

    raise NetworkSecurityException(
        e,
        sys
    ) from e
