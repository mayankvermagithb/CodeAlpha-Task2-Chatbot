import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Collect FAQs dataset
FAQ_DATA = [
    {"question": "what is your return policy?", "answer": "You can return any product within 30 days of purchase for a full refund."},
    {"question": "how long does shipping take?", "answer": "Standard shipping takes 3-5 business days. Express shipping takes 1-2 days."},
    {"question": "how can i track my order?", "answer": "Once shipped, an email containing a tracking link will be sent directly to you."},
    {"question": "what payment methods do you accept?", "answer": "We accept all major credit cards, PayPal, and Apple Pay."},
    {"question": "how do i contact customer support?", "answer": "You can reach support 24/7 via email at support@example.com or phone at 1-800-555-0199."}
]

def clean_and_match(user_query):
    # Extract questions for NLP vector fitting
    faq_questions = [item["question"] for item in FAQ_DATA]
    all_texts = faq_questions + [user_query]
    
    # 2. Text Preprocessing and TF-IDF Vectorization
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    
    # 3. Compute Cosine Similarity between user query and FAQ corpus
    similarity_scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])[0]
    
    best_match_idx = similarity_scores.argmax()
    highest_score = similarity_scores[best_match_idx]
    
    # 4. Display best matching answer if threshold is met
    if highest_score > 0.3:  # 30% match confidence threshold
        return FAQ_DATA[best_match_idx]["answer"]
    else:
        return "I'm sorry, I couldn't find a matching answer to your question in our system. Please try rephrasing!"

def run_chatbot():
    print("=========================================")
    print("   Welcome to the Automated FAQ Chatbot   ")
    print("      (Type 'exit' or 'quit' to close)    ")
    print("=========================================\n")
    
    while True:
        user_input = input("You: ").strip().lower()
        if user_input in ['exit', 'quit']:
            print("Chatbot: Goodbye! Have a wonderful day.")
            break
        if not user_input:
            continue
            
        bot_response = clean_and_match(user_input)
        print(f"Chatbot: {bot_response}\n")

if __name__ == "__main__":
    run_chatbot()