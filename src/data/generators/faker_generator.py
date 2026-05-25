import random
import re
from faker import Faker
from .base import DataGenerator
from typing import List, Dict, Any
from src.data.taxonomy import load_entities_config

class FakerNERGenerator(DataGenerator):
    def __init__(self, locales: List[str] = None):
        self.locales = locales or ["en_US"]
        self.faker = Faker(self.locales)
        
        config = load_entities_config()
        self.entities_config = config.get("entities", [])
        self.entity_names = [e["name"] for e in self.entities_config]
        
        # Build mapping of entity -> available faker providers
        self.providers = {}
        for e in self.entities_config:
            if "faker_providers" in e and e["faker_providers"]:
                self.providers[e["name"]] = e["faker_providers"]
                
        # Basic templates. A robust template engine would load these from a file.
                self.templates = [
            "The new employee {FIRST_NAME} joined the company yesterday and will be assigned to the onboarding program.",
            "The family name {LAST_NAME} appears on the official census records for the region.",
            "Full name {FULL_NAME} was entered into the client management system.",
            "According to the medical chart, the patient's date of birth is {DATE_OF_BIRTH}.",
            "Please contact the user via email address {EMAIL} for any follow‑up.",
            "The individual's social security number {SSN} has been recorded for tax purposes.",
            "A transaction using credit card number {CREDIT_CARD} was flagged for fraud review.",
            "Device ID {DEVICE_ID} reported an unexpected error during diagnostics.",
            "Deliver the package to the address {STREET_ADDRESS} as indicated in the shipping order.",
            "The city of residence listed is {CITY}, which is used for demographic analysis.",
            "State code {STATE} is required to complete the shipping label.",
            "The ZIP code entered was {ZIP_CODE}, which needs verification.",
            "Country of origin {COUNTRY} must be confirmed for regulatory compliance.",
            "Reach the contact at phone number {PHONE_NUMBER} during business hours.",
            "Passport number {PASSPORT} was scanned and stored securely.",
            "Driver's license number {DRIVERS_LICENSE} is on file for verification.",
            "Bank account number {BANK_ACCOUNT} was updated in the financial system.",
            "Reported income amount for the fiscal year is {INCOME} as per the tax documents.",
            "Social media handle {SOCIAL_MEDIA_HANDLE} was retrieved from the user's profile.",
            "The vehicle identification number {VIN} matches the registration details.",
            "License plate {LICENSE_PLATE} was captured by the traffic camera."
        ]

    def _generate_value(self, entity_name: str) -> str:
        """Dynamically call faker provider for the entity."""
        if entity_name not in self.providers or not self.providers[entity_name]:
            return f"[{entity_name}]" # Fallback
            
        provider_name = random.choice(self.providers[entity_name])
        
        try:
            # Some custom providers might not exist in base Faker, fallback gracefully
            if hasattr(self.faker, provider_name):
                return str(getattr(self.faker, provider_name)())
            else:
                # If provider is missing (e.g. disease), just return a mock string for now
                return f"mock_{provider_name}_{random.randint(100,999)}"
        except Exception:
            return f"mock_{entity_name}_{random.randint(100,999)}"

    def generate(self, volume: int) -> List[Dict[str, Any]]:
        dataset = []
        generator_name = "NERfaker"
        for idx in range(volume):
            template = random.choice(self.templates)
            
            # Find all placeholders in the template
            placeholders = re.findall(r'\{([A-Z_]+)\}', template)
            
            # Generate values
            values = {entity: self._generate_value(entity) for entity in placeholders}
            
            # Robust token-aware replacement
            text = template
            spans = []
            
            # Replace sequentially and track spans
            for entity in placeholders:
                placeholder = f"{{{entity}}}"
                if placeholder in text:
                    start_idx = text.find(placeholder)
                    val = values[entity]
                    text = text.replace(placeholder, val, 1)
                    end_idx = start_idx + len(val)
                    spans.append({
                        "label": entity,
                        "start": start_idx,
                        "end": end_idx,
                        "value": val,
                        "Template_ID": idx + 1,
                        "Template_category": "",
                        "Generator_name": generator_name
                    })
            
        
            spans = sorted(spans, key=lambda x: x["start"])
            
            dataset.append({
                "text": text,
                "spans": spans
            })
            
        return dataset
