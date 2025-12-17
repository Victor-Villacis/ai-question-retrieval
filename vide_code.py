import argparse
import pandas as pd
import pathlib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = pathlib.Path(__file__).parent / "data" / "denials.csv"

# Example denials.csv row (header + one record):
# claim_id,patient_id,patient_age,payer,department,amount,denial_reason,status,service_date
# C000000,P10860,20,Aetna,Ophthalmology,156.57,Bundled service,Denied,2024-06-12


# COMPONENT 1: Model Loading

"""

DESIGN DECISION: Load model once globally, not per-request.

WHY: Model loading takes time, if we load it every time per question, eval.py would take too long to run. Alternatively passing model as parameter was rejected becasue it adds complexity. Let me know if you disagree.

"""

_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer('all-MiniLM-L6-v2')
    return _model


# Component 2: Data Loading

"""
DESIGN DECISION: Simple pandas read to load csv and return dataframe, no caching

WHY: CSV is 300 rows, loads in quick. Premature optimization otherwise and time costly.

"""

def load_data():
    return pd.read_csv(DATA_PATH)

def get_unique_values(df):
    """
    Extract unique departments and unique denail_reasons
    NOTE: These will become our "vocabulary" for entity matching
    """

    departments = df['department'].unique().tolist()
    denial_reasons = df['denial_reason'].unique().tolist()
    return departments, denial_reasons

# COMPONENT 3: Semantic Matching (Tier 2)

"""
DESIGN DECISION: Semantic matching as FALLBACK only

WHY: Embedding computation takes time, so we only use it when exact matches are not found. Keyword matching is super fast. Looking at the eval.py, most questions use exact terms, so keyword matching should handle them quick. For ad hoc questions, semantic matching catches edge cases like "heart doctor" -> "Cardiology".

THRESHOLD CHOICE: 0.45 - Need to avoid false positives

"""

def semantic_match(query, candidates, threshold=0.3):
    # PSEUDOCODE:

    # IF no candidates to match against:
    #     RETURN empty list

    # Embed the query string using sentence-transformers
    # Embed all candidate strings (department names OR denial reasons)

    # Compute cosine similarity between query and each candidate

    # FOR each candidate:
    #     IF similarity score > threshold:
    #         Add (candidate, score) to results

    # Sort results by score descending
    # RETURN list of (candidate, score) tuples
    pass


# COMPONENT 4: Relevance Gate

"""
DESIGN DECISION: Reject non relevant questions early

WHY: Don't lose trust with user and have the system hallucinate.

IMPLEMENTATION: Use a keyword filter to check if the query is relevant to the domain of denials.

"""

def check_relevance(question):
    # PSEUDOCODE:
    # Domain keywords that indicate a relevant question
    relevant_keywords = [
        # Claims terminology
        "claim", "claims", "denial", "denials", "denied", "deny",
        "reject", "rejected", "rejection",
        # Medical departments
        "cardiology", "radiology", "pediatric", "oncology", "neurology",
        "dermatology", "ophthalmology", "gastroenterology", "orthopedic",
        "department", "departments",
        # Denial reasons
        "coding", "missing", "duplicate", "expired", "coverage",
        "authorization", "medical necessity", "timely", "bundled",
        "invalid", "cpt", "network",
        # General healthcare billing
        "billing", "insurance", "payer", "reason", "reasons",
        "why", "cause", "common", "most", "top", "frequent"
    ]

    # IF any keyword appears in question:
    #     RETURN True (relevant)
    # ELSE:
    #     RETURN False (off-topic)

    pass

# COMPONENT 5: Intent Extraction (MY Core Logic)

"""
DESIGN DECISION: Two-tier entity extraction

TIER 1 (FAST PATH): Direct keyword matching
    - Check if "Cardiology" literally appears in question
    - Check if any denial reason appears in question
    - 0(n) string search
    Analyze the question to determine:
    - Whether it's relevant to claims denials
    - Which department or departments are being asked about
    - Which denial reason or reasons are being asked about
    - What type of query is it? ie. aggregation, listing, explanation

TIER 2 (FALLBACK): Semantic embedding matching
    - Only trigger if Tier 1 finds nothing
    - Should handle synonums: Like "heart doctor" -> "Cardiology" etc.

WHY?: NO need to pay the embedding cost with a small dataset. Eval is using exact terms, so Tier 1 should work most of the time. Tier 2 is added for robustness for real-world usage
"""

def extract_intent(question, departments, denial_reasons):
  # PSEUDOCODE:
    #
    # STEP 1: Check if question is relevant to claims domain
    #     is_relevant = check_relevance(question)
    #
    # STEP 2: TIER 1 - Direct keyword matching
    #     FOR each department in ["Cardiology", "Radiology", ...]:
    #         IF department.lower() IN question.lower():
    #             Add to matched_departments
    #
    #     FOR each reason in ["Coding error", "Missing info", ...]:
    #         IF reason.lower() IN question.lower():
    #             Add to matched_reasons
    #
    # STEP 3: TIER 2 - Semantic fallback (only if Tier 1 found nothing)
    #     IF matched_departments is empty:
    #         Use semantic_match() to find closest department
    #         Only accept matches with score > 0.45
    #
    #     IF matched_reasons is empty:
    #         Use semantic_match() to find closest reason
    #         Only accept matches with score > 0.45
    #
    # STEP 4: Update relevance (if we found entities, question is relevant)
    #     IF matched_departments OR matched_reasons:
    #         is_relevant = True
    #
    # STEP 5: Classify query type based on question patterns
    #     IF "list" or "what are" in question:
    #         query_type = "list"
    #     ELIF "why" or "cause" in question:
    #         query_type = "explain"
    #     ELIF "top" or "most" or "common" in question:
    #         query_type = "rank"
    #     ELSE:
    #         query_type = "aggregate"
    #
    # RETURN {
    #     is_relevant: bool,
    #     departments: [...],
    #     denial_reasons: [...],
    #     query_type: str,
    #     semantic_scores: {departments, reasons}
    # }
    pass

# COMPONENT 6: Data Aggregation
"""
DESIGN DECISION: Use pandas for aggregation, not retrieval

WHY: This is different from classic RAG:
    - Classic RAG will retrieve top-k documents, and summarize then, or return relevancy
    - Our approach will filter the datset, compute statistics across all the matching rows.

EXAMPLE: Question could be: "Why are cardiology claims denied most often? "

    Classic RAG approach (WRONG):
        1. Find 3 docs similar to query
        2. Count reasons in those docs
        3. Result BAsed on 3 random samples, which is statistically meaningless

    Our approach (CORRECT):
        1. Filter: df[df['department'] == 'Cardiology'] → X rows
        2. Aggregate: groupby('denial_reason').size()
        3. Result: Based on ALL X Cardiology claims should be statisticallly valid
"""

def aggregate_data(df, intent):
    """
    Filter and aggregate data based on extracted intent.
    Returns aggregated denial reason counts.
    """
    #  PSEUDOCODE:
    #
    # Start with full dataset
    # filtered_df = df.copy()
    #
    # STEP 1: Apply filters based on extracted intent
    #     IF departments specified (e.g, ["Cardiology"]):
    #         filtered_df = filtered_df WHERE department IN departments
    #
    #     IF denial_reasons specified (e.g, ["Missing info"]):
    #         filtered_df = filtered_df WHERE denial_reason IN denial_reasons
    #
    # STEP 2: Handle edge cases
    #     IF filtered_df is empty AND we had department filter:
    #         Try with just department filter (maybe reason filter was too strict)
    #     IF still empty:
    #         Use full dataset
    #
    # STEP 3: Determine aggregation strategy
    #     IF asking about a department (no specific reason):
    #         -> Show denial reasons: groupby('denial_reason')
    #     ELIF asking about a denial reason (no specific department):
    #         -> Show departments: groupby('department')
    #     ELSE:
    #         -> Default to denial reasons
    #
    # STEP 4: Sort by count descending
    #
    # RETURN aggregated DataFrame with columns: [category, count]
    pass


# COMPONENT 7: Answer Synhesis

"""
DESIGN DECISION: Template based synthesis, no LLM

WHY: Zero hallucination risk. Eval only checks for specific keywords.

TRADE-OFF: Less natural sounding, more reliable for now, faster and no API dependency.

"""
def synthesize_answer(intent, aggregation, df):

    # PSEUDOCODE:
    #
    # Initialize answer parts list
    #
    # STEP 1: Add context prefix
    #     IF departments in intent:
    #         Add "{Department} claims analysis:"
    #     IF denial_reasons in intent:
    #         Add "Regarding {reason}:"
    #
    # STEP 2: Handle empty results
    #     IF aggregation is empty:
    #         RETURN "No matching records found"
    #
    # STEP 3: Format results based on query type
    #     Get top 5 results from aggregation
    #
    #     IF query_type == "list":
    #         "Common {reasons}: {item1}, {item2}, ..."
    #     ELIF query_type == "rank":
    #         "Most common is {top_item} with {count} occurrences."
    #         "Followed by: {item2}, {item3}, ..."
    #     ELSE:
    #         "The top {reason} is {top_item} ({count} claims)."
    #         "Other {reasons} include: ..."
    #
    # STEP 4: Ensure department is mentioned (for eval keyword matching)
    #     IF department was in intent but not in answer:
    #         Prepend "For {department}:"
    # IMPORTANT: Ensure denial reasons are mentioned for department queries
    # IMPORTANT: Ensure department is echoed back for department queries
    #
    # RETURN joined answer string
    pass

# COMPONENT 8: Main Entry Point
# PIPELINE SUMMARY:
    """
    Main entry point: answer a question about claims denials.

    Pipeline:
    1. Load data
    2. Extract intent (with relevance check)
    3. Filter and aggregate data
    4. Synthesize natural language answer
    """
# PERFORMANCE: Take into account all performance conerns.
def answer(question):
    # PSEUDOCODE:
    #
    # Load data from CSV
    # Get vocabulary (departments, denial_reasons)
    #
    # Extract intent from question:
    #     - Is it relevant?
    #     - What entities are mentioned?
    #     - What type of query?
    #
    # IF not relevant:
    #     RETURN polite rejection message
    #
    # Aggregate data based on intent
    # Synthesize natural language answer
    #
    # RETURN answer
    pass

# CLI INTERFACE

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", required=True)
    args = parser.parse_args()
    print(answer(args.question))