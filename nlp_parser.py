"""
Natural Language Preference Parser:
Extracts structured travel parameters (origin, destination, days, travelers, budget, interests, pace)
from free-form text queries.
Supports:
1. Fast rule-based Regex and Entity matching (works 100% offline, zero dependencies)
2. Optional Google Gemini LLM parser when GEMINI_API_KEY is configured in .env
"""
import re
import json
from typing import Dict, Any, List, Optional
import config

# List of known destinations and origins for matching
KNOWN_DESTINATIONS = [
    "Coorg", "Bengaluru", "Bangalore", "Mysuru", "Mysore", "Hampi", "Gokarna",
    "Chikmagalur", "Ooty", "Goa", "Munnar", "Wayanad", "Udupi", "Jaipur",
    "Delhi", "New Delhi", "Agra", "Hyderabad", "Alleppey", "Alappuzha",
    "Chennai", "Mumbai", "Kochi", "Pune", "Kolkata"
]

INTEREST_KEYWORDS = {
    "Nature": ["nature", "waterfall", "waterfalls", "scenic", "greenery", "hills", "mountains", "forest", "lakes"],
    "Adventure": ["adventure", "trek", "trekking", "hiking", "kayaking", "watersports", "safari", "rafting"],
    "Heritage": ["heritage", "history", "historical", "palace", "palaces", "fort", "forts", "museum", "ruins", "monument"],
    "Temples": ["temple", "temples", "spiritual", "shrine", "monastery", "divine", "pilgrimage"],
    "Beaches": ["beach", "beaches", "coast", "coastal", "sea", "ocean", "waves"],
    "Shopping": ["shopping", "bazaar", "market", "silk", "handicrafts", "souvenirs", "jewellery"],
    "Food": ["food", "culinary", "dishes", "eating", "street food", "local food", "biryani", "cuisine", "tasting", "cafe"],
    "Relaxation": ["relax", "relaxation", "peaceful", "quiet", "leisure", "spa", "chill", "calm", "serene"],
    "Wildlife": ["wildlife", "animals", "elephant", "elephants", "birds", "sanctuary", "zoo", "safari"],
    "Photography": ["photography", "photos", "viewpoint", "panoramic", "views", "sunrise", "sunset", "picturesque"]
}

def parse_natural_language_query(text: str) -> Dict[str, Any]:
    """
    Main entrypoint: parses natural language travel prompt into structured dictionary.
    Falls back gracefully between LLM and Regex.
    """
    if not text or not text.strip():
        return {}

    # 1. Attempt LLM extraction if Gemini API key exists
    if config.GEMINI_API_KEY.strip():
        llm_result = _extract_with_gemini(text)
        if llm_result:
            return llm_result

    # 2. Rule-based regex extraction (offline default)
    return _extract_with_rules(text)

def _extract_with_rules(text: str) -> Dict[str, Any]:
    """Rule-based regex & heuristic travel entity extractor."""
    extracted = {}
    lower_text = text.lower()

    # 1. Extract Duration (e.g. "3 days", "3-day", "a week", "weekend")
    duration_match = re.search(r'(\d+)\s*(?:-| )*(?:day|days|night|nights)', lower_text)
    if duration_match:
        extracted["duration_days"] = int(duration_match.group(1))
    elif "weekend" in lower_text:
        extracted["duration_days"] = 2
    elif "week" in lower_text:
        extracted["duration_days"] = 7

    # 2. Extract Budget (e.g. "15000", "₹20,000", "budget of 25k", "under 10000", "cheap", "luxury")
    budget_match = re.search(r'(?:budget|cost|around|under|₹|rs\.?|inr)\s*(?:of\s*)?(\d+(?:,\d+)*(?:\s*k)?)', lower_text)
    if budget_match:
        raw_b = budget_match.group(1).replace(",", "").strip()
        if raw_b.endswith("k"):
            val = float(raw_b[:-1]) * 1000
        else:
            val = float(raw_b)
        extracted["budget"] = val
    elif re.search(r'\b(\d{4,6})\b', lower_text):
        # Bare numbers between 4 and 6 digits often denote budget
        num = float(re.search(r'\b(\d{4,6})\b', lower_text).group(1))
        extracted["budget"] = num

    # Budget tier / accommodation preference
    if "cheap" in lower_text or "budget" in lower_text or "backpack" in lower_text:
        extracted["accommodation"] = "Budget"
        extracted["transport"] = "Shared Cab / Auto"
    elif "luxury" in lower_text or "premium" in lower_text or "5 star" in lower_text:
        extracted["accommodation"] = "Luxury"
        extracted["transport"] = "Private Cab"

    # 3. Extract Number of Travelers (e.g. "for 2 people", "family of 4", "solo", "couple")
    travelers_match = re.search(r'(\d+)\s*(?:people|persons|travelers|adults|friends)', lower_text)
    if travelers_match:
        extracted["travelers"] = int(travelers_match.group(1))
    elif "solo" in lower_text:
        extracted["travelers"] = 1
    elif "couple" in lower_text or "partner" in lower_text:
        extracted["travelers"] = 2
    elif "family" in lower_text:
        extracted["travelers"] = 4

    # 4. Extract Origin and Destination
    # Look for patterns: "from <origin> to <dest>"
    from_to_match = re.search(r'from\s+([a-zA-Z\s]+?)\s+to\s+([a-zA-Z\s]+?)(?:\s+with|\s+for|\s+in|\s+under|\.|$)', text, re.IGNORECASE)
    if from_to_match:
        origin_candidate = from_to_match.group(1).strip()
        dest_candidate = from_to_match.group(2).strip()
        extracted["origin"] = _match_known_location(origin_candidate)
        extracted["destination"] = _match_known_location(dest_candidate)
    else:
        # Check for destination directly in text
        for dest in KNOWN_DESTINATIONS:
            if re.search(r'\b' + re.escape(dest.lower()) + r'\b', lower_text):
                extracted["destination"] = _canonical_city_name(dest)
                break

    # 5. Extract Interests
    detected_interests = []
    for category, keywords in INTEREST_KEYWORDS.items():
        for kw in keywords:
            if re.search(r'\b' + re.escape(kw) + r'\b', lower_text):
                if category not in detected_interests:
                    detected_interests.append(category)
                break
    if detected_interests:
        extracted["interests"] = detected_interests

    # 6. Extract Travel Pace
    if "relaxed" in lower_text or "slow" in lower_text or "chill" in lower_text:
        extracted["pace"] = "Relaxed"
    elif "packed" in lower_text or "fast" in lower_text or "quick" in lower_text or "maximum" in lower_text:
        extracted["pace"] = "Packed"
    elif "balanced" in lower_text or "moderate" in lower_text:
        extracted["pace"] = "Balanced"

    return extracted

def _match_known_location(candidate: str) -> str:
    """Matches a candidate city string to standard known locations."""
    c_clean = candidate.strip().title()
    for known in KNOWN_DESTINATIONS:
        if known.lower() in candidate.lower():
            return _canonical_city_name(known)
    return c_clean

def _canonical_city_name(name: str) -> str:
    """Normalizes alternate spellings."""
    n = name.strip().title()
    if n in ["Bangalore", "Bengaluru"]:
        return "Bengaluru"
    if n in ["Mysore", "Mysuru"]:
        return "Mysuru"
    if n in ["Alappuzha", "Alleppey"]:
        return "Alleppey"
    if n in ["New Delhi", "Delhi"]:
        return "Delhi"
    return n

def _extract_with_gemini(text: str) -> Optional[Dict[str, Any]]:
    """Optional LLM parsing using google.generativeai if API key is active."""
    try:
        import google.generativeai as genai
        genai.configure(api_key=config.GEMINI_API_KEY)
        model = genai.GenerativeModel("gemini-1.5-flash")
        
        prompt = f"""
        Extract travel planning parameters from the following user prompt as clean JSON.
        User prompt: "{text}"

        Available interests: ["Nature", "Adventure", "Heritage", "Temples", "Beaches", "Shopping", "Food", "Relaxation", "Wildlife", "Photography"]
        Available paces: ["Relaxed", "Balanced", "Packed"]
        Available accommodation: ["Budget", "Mid-Range", "Luxury"]
        Available transport: ["Public Transit", "Shared Cab / Auto", "Rental Car / Bike", "Private Cab"]

        Return ONLY a raw JSON object with keys:
        - "origin" (string or null)
        - "destination" (string or null)
        - "duration_days" (integer or null)
        - "travelers" (integer or null)
        - "budget" (float or null)
        - "interests" (list of strings matching available interests)
        - "pace" (string or null)
        - "accommodation" (string or null)
        - "transport" (string or null)
        """
        response = model.generate_content(prompt)
        content = response.text.strip()
        # Clean potential markdown formatting
        if content.startswith("```json"):
            content = content[7:]
        if content.endswith("```"):
            content = content[:-3]
        parsed = json.loads(content.strip())
        return {k: v for k, v in parsed.items() if v is not None}
    except Exception:
        # Fall back silently to regex rules
        return None
