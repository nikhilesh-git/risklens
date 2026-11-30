# Dataset Card: `customers`

- **Source**: Synthetic onboarding table (`data/generate_synthetic.py`)
- **Primary Key**: `customer_id` (HMAC-SHA256 salted prefix `cust_*`)
- **Grain**: One row per synthetic borrower profile (~200,000 clean rows)
- **Privacy Controls**: Direct identifiers (`phone_hash`, `address_hash`, `primary_device_hash`) are irreversibly hashed using salted HMAC-SHA256; zero real PII is generated or stored.
- **Injected Quality Faults**: Null `income_annual`, invalid `signup_date` (`2099-13-45`), duplicate `customer_id` rows — quarantined by `risklens/validation/quarantine.py`.
- **Known Limitations**: Synthetic lognormal income distribution and planted shared-identifier fraud rings (~400 rings) are calibrated for reproducible ML benchmarking rather than real bureau demographics.
