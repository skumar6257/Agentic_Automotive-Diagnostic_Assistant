"""
Agent Node: Web Search Fallback
Queries live automotive sources for missing specs, torque values, and procedures
when local vector database and graph context lack specific details.
"""
import os
import sys

def web_search_agent(state: dict) -> dict:
    """
    Searches the live web for missing diagnostic manuals, DTC specs, and torque ratings.
    Guaranteed zero-crash execution.
    """
    print("--- [Web Search Agent] Hunting the web for missing manuals ---")

    vehicle = state.get("vehicle_info", "")
    dtc = state.get("dtc_code", "")
    # Try detailed query first, then progressively broader queries if ddgs returns empty
    candidate_queries = [
        f"{vehicle} {dtc} diagnostic steps torque specs".strip(),
        f"{vehicle} {dtc}".strip(),
        f"{dtc} automotive diagnostic repair steps".strip(),
    ]

    results = ""
    last_error = None

    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS

        for q in candidate_queries:
            if not q:
                continue
            print(f"Executing search: {q}")
            try:
                with DDGS() as ddgs:
                    search_hits = list(ddgs.text(q, max_results=3))
                if search_hits:
                    formatted = []
                    for hit in search_hits:
                        title = hit.get("title", "OEM Source")
                        body = hit.get("body", "")
                        href = hit.get("href", "")
                        formatted.append(f"Source: {title} ({href})\nExcerpt: {body}")
                    results = "\n\n".join(formatted)
                    print(f"-> [Web Search Agent] Successfully retrieved {len(search_hits)} external excerpts.")
                    break
            except Exception as inner_err:
                last_error = inner_err
                print(f"-> [Web Search Agent] Query '{q}' returned notice: {inner_err}. Trying broader query...")

        if not results:
            msg = f"No external web results found ({last_error}). Diagnostic synthesis will proceed using internal OEM knowledge."
            print(f"-> [Web Search Agent] {msg}")
            results = msg

    except Exception as e:
        print(f"-> [Web Search Agent] Search notice: {e}. Proceeding with internal knowledge.")
        results = f"Web search notice: {e}. Diagnostic synthesis will proceed using internal OEM knowledge."

    state["web_search_results"] = results
    return state