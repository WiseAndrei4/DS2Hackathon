"""Who the explanation is for, and which kinds of findings they care about most.

Weights multiply an insight's own score when the summary picks its findings.
"""

PERSONAS = {
    "general": "a member of the public with no data background",
    "commuter": "a resident getting around by bus, tram, bike or car who wants to know where to go and what to expect",
    "city_officer": "a city officer who decides on services, infrastructure and budgets",
    "data_engineer": "a data engineer who wants precise details about schema, quality and models",
}

PRIORITIES: dict[str, dict[str, float]] = {
    "general": {"status": 1.0, "forecast": 0.9, "recommendation": 0.9},
    "commuter": {"status": 1.0, "forecast": 1.1, "recommendation": 1.0, "accessibility": 0.9, "maintenance": 0.3,
                 "anomaly": 0.3, "correlation": 0.2, "segment": 0.3, "data_freshness": 0.5},
    "city_officer": {"forecast": 1.0, "maintenance": 1.0, "accessibility": 1.0, "seasonality": 0.9, "trend": 0.9,
                     "status": 0.8, "data_freshness": 0.8},
    "data_engineer": {"anomaly": 1.0, "correlation": 0.9, "data_freshness": 1.0, "forecast": 0.9, "status": 0.6},
}
