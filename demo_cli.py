"""
AI Research Paper Tutor - Terminal Demo Mode
===========================================

Run this file if Streamlit preview is not available in Ed:

    python3 demo_cli.py

This version uses only Python built-in libraries. It reads a .txt paper,
summarizes it with keyword/sentence analysis, and lets the user ask questions.
"""

import re


PERSONAS = {
    "1": "Beginner",
    "2": "CS Student",
    "3": "Researcher",
    "4": "Industry Professional",
}


def sentences_from_text(text):
    """Split paper text into readable sentences."""
    normalized = re.sub(r"\s+", " ", text)
    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    return [sentence.strip() for sentence in sentences if len(sentence.strip()) > 35]


def keyword_scores(text):
    """Count meaningful words in the paper."""
    stop_words = {
        "about", "after", "also", "among", "because", "between", "could", "during",
        "each", "from", "have", "into", "more", "most", "other", "paper", "research",
        "results", "should", "study", "such", "than", "that", "their", "there",
        "these", "this", "through", "using", "were", "when", "where", "which",
        "while", "with", "within", "would",
    }
    words = re.findall(r"[A-Za-z][A-Za-z-]{3,}", text.lower())
    scores = {}
    for word in words:
        if word not in stop_words:
            scores[word] = scores.get(word, 0) + 1
    return scores


def top_keywords(text, limit=10):
    scores = keyword_scores(text)
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [word for word, _ in ranked[:limit]]


def relevant_sentences(text, query_terms, limit=5):
    sentences = sentences_from_text(text)
    ranked = []
    for sentence in sentences:
        lower_sentence = sentence.lower()
        score = sum(lower_sentence.count(term.lower()) for term in query_terms)
        if score:
            ranked.append((score, sentence))
    ranked.sort(key=lambda item: -item[0])
    return [sentence for _, sentence in ranked[:limit]]


def print_summary(text, persona):
    sentences = sentences_from_text(text)
    keywords = top_keywords(text)
    intro = " ".join(sentences[:3]) if sentences else "Not enough readable sentence text was found."
    method_terms = ["method", "data", "sample", "analysis", "model", "survey", "experiment", "participants"]
    result_terms = ["result", "finding", "show", "increase", "decrease", "significant", "association"]
    methods = relevant_sentences(text, method_terms, 4)
    results = relevant_sentences(text, result_terms, 4)

    print("\n" + "=" * 72)
    print("AI RESEARCH PAPER TUTOR - DEMO MODE")
    print("=" * 72)
    print(f"Persona: {persona}")

    print("\nEXECUTIVE SNAPSHOT")
    print(intro)

    print("\nMAIN IDEA")
    if keywords:
        print("The paper appears to focus on: " + ", ".join(keywords[:6]))
    else:
        print("The program could not detect strong keywords.")

    print("\nHOW IT WORKS")
    if methods:
        for sentence in methods:
            print("- " + sentence)
    else:
        print("- The program extracted text and searched for method-related statements.")

    print("\nKEY RESULTS")
    if results:
        for sentence in results:
            print("- " + sentence)
    else:
        print("- No clear result sentences were found by the rule-based demo.")

    print("\nKEY TERMS")
    for word in keywords:
        print(f"- {word.title()}: frequently mentioned term in the paper.")


def ask_questions(text):
    print("\nAsk questions about the paper. Type 'quit' to stop.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            break

        query_terms = [
            term.strip(".,:;!?()[]{}\"'").lower()
            for term in question.split()
            if len(term.strip(".,:;!?()[]{}\"'")) > 3
        ]
        matches = relevant_sentences(text, query_terms, 5)
        if matches:
            print("\nRelevant lines found:")
            for match in matches:
                print("- " + match)
        else:
            print("\nNo strong match found. Try asking using keywords from the summary.")


def main():
    print("AI Research Paper Tutor - Terminal Demo")
    print("Use this when Streamlit preview is not available in Ed.")
    path = input("Enter path to a .txt paper file: ").strip()

    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as file:
            text = file.read()
    except FileNotFoundError:
        print("File not found. Upload a .txt paper file to Ed, then run this again.")
        return

    if not text.strip():
        print("The file is empty.")
        return

    print("\nChoose your background:")
    print("1. Beginner")
    print("2. CS Student")
    print("3. Researcher")
    print("4. Industry Professional")
    choice = input("Enter 1-4: ").strip()
    persona = PERSONAS.get(choice, "Beginner")

    print_summary(text, persona)
    ask_questions(text)


if __name__ == "__main__":
    main()
