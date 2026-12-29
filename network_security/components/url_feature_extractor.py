
import ipaddress
from urllib.parse import urlparse


class URLFeatureExtractor:

    def __init__(self, url: str):

        if not isinstance(url, str) or not url.strip():
            raise ValueError("URL must be a non-empty string")

        url = url.strip()

        if "://" not in url:
            url = "https://" + url

        self.url = url
        self.parsed_url = urlparse(url)

        self.domain = (self.parsed_url.hostname or "").lower()

        if not self.domain:
            raise ValueError("Invalid URL: hostname not found")

    def extract_url_features(self):

        # ------------------------------------------------
        # 1. Domain information
        # ------------------------------------------------

        try:
            ipaddress.ip_address(self.domain)
            is_domain_ip = 1

        except ValueError:
            is_domain_ip = 0

        if is_domain_ip:

            tld = ""
            no_of_subdomain = 0

        else:

            domain_parts = self.domain.split(".")

            tld = (
                domain_parts[-1]
                if len(domain_parts) > 1
                else ""
            )

            no_of_subdomain = max(
                len(domain_parts) - 2, 0
            )

        # ------------------------------------------------
        # 2. Character statistics
        # ------------------------------------------------

        letters = sum(
            char.isalpha() for char in self.url
        )

        digits = sum(
            char.isdigit() for char in self.url
        )

        special_chars = sum(
            not char.isalnum() for char in self.url
        )

        # ------------------------------------------------
        # 3. Suspicious keyword detection
        # ------------------------------------------------

        suspicious_words = [
            "login",
            "verify",
            "update",
            "secure",
            "account",
            "signin",
            "password",
            "banking",
            "confirm",
            "wallet"
        ]

        url_lower = self.url.lower()

        has_suspicious_words = int(
            any(
                word in url_lower
                for word in suspicious_words
            )
        )

        # ------------------------------------------------
        # 4. Extract URL features
        # ------------------------------------------------

        features = {

            "URLLength": len(self.url),

            "DomainLength": len(self.domain),

            "IsDomainIP": is_domain_ip,

            "TLD": tld,

            "TLDLength": len(tld),

            "NoOfSubDomain": no_of_subdomain,

            "IsHTTPS": int(
                self.parsed_url.scheme.lower() == "https"
            ),

            "NoOfDigitsInURL": digits,

            "NoOfLettersInURL": letters,

            "NoOfSpecialCharsInURL": special_chars,

            "NoOfEqualsInURL": self.url.count("="),

            "NoOfQMarkInURL": self.url.count("?"),

            "NoOfAmpersandInURL": self.url.count("&"),

            "HasAtSymbol": int(
                "@" in self.url
            ),

            "HasHyphenInDomain": int(
                "-" in self.domain
            ),

            "HasIPAddress": is_domain_ip,

            "HasSuspiciousWords": has_suspicious_words,

            "HasPercentEncoding": int(
                "%" in self.url
            ),

            "HasDoubleSlashInPath": int(
                "//" in self.parsed_url.path
            )
        }

        return features
