# filters.py
import re
from typing import List, Set

FILTER_PATTERNS = {
    "topics": [
        r"విష్ణు", r"సహస్రనామం", r"విష్ణుసహస్రనామం",
        r"శ్రీ", r"లక్ష్మీ", r"నారాయణ", r"హరి"
    ],
    "sections": [
        r"అధ్యాయం", r"అధికారం", r"పాదం", r"శ్లోకం"
    ]
}


def extract_filter_names(text: str) -> List[str]:
    """
    Extract predefined filter names from text using regex patterns.
    """
    filters: Set[str] = set()
    
    text_upper = text.upper()
    
    for category, patterns in FILTER_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text_upper):
                filters.add(f"{category}:{pattern}")
    
    return sorted(list(filters))