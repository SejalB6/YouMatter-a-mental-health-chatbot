import torch
from flask import Flask, request, jsonify
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from flask_cors import CORS  
import random

app = Flask(__name__)  
CORS(app)  

# Load Chatbot Model
model_name = "microsoft/DialoGPT-medium"
model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Load Emotion Recognition Model
emotion_analyzer = pipeline("text-classification", model="bhadresh-savani/distilbert-base-uncased-emotion", top_k=1)

# Track user state
user_data = {}

# Greeting Messages
greetings = [
    "Hey there! 😊 How are you feeling today?",
    "Hi! I’m here for you. What’s on your mind? 💙",
    "Hello! I’d love to hear how you're doing today. 💬"
]

# Emotion-Based Responses (Fixed for Joy & Love)
emotion_responses = {
    "sadness": "I’m really sorry you're feeling this way. You're not alone. Want to share what’s been on your mind? 💙",
    "anger": "I hear you. That sounds frustrating. Want to talk about it?",
    "joy": "That’s wonderful! 🌟 What made you smile today? Tell me more!",
    "love": "That’s beautiful! 💖 Love is a powerful emotion. Who or what made you feel this way?",
    "happiness": "I love hearing that! 😊 What’s something that brought you happiness today?",
    "fear": "I understand why you feel this way. Fear can be overwhelming. Want to talk about what’s worrying you?",
    "shame": "I can imagine that was really hard. Nobody deserves to feel ashamed. Do you want to talk about it?",
    "guilt": "I see that you’re feeling guilty. That must be tough. Do you want to talk about what’s on your mind?"
}

# Coping Tips
tips = {
    "sadness": [
        "Try writing down your thoughts—it can help release bottled-up emotions. 📝",
        "Listen to music that comforts you. 🎵",
        "Go for a short walk—fresh air can help clear your mind. 🌿"
    ],
    "anger": [
        "Take deep breaths—inhale for 4 seconds, hold for 7, and exhale for 8. It helps reset your emotions. 🧘",
        "Squeeze a stress ball or punch a pillow to release built-up energy. 🏋️",
        "Write down your anger, then rip up the paper—it’s a symbolic way to let go. ✍️"
    ],
    "fear": [
        "Try grounding yourself with the **5-4-3-2-1 technique**: Name 5 things you see, 4 you can touch, 3 you hear, 2 you smell, and 1 you taste. 🌍",
        "Remind yourself that fear is temporary—it will pass. 💙",
        "Breathe deeply and repeat a calming phrase like 'I am safe.' 🧘‍♂️"
    ],
}

# Completion Words (User finished a topic)
completion_words = ["okay", "thanks", "alright", "done", "fine", "got it", "understood"]

@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.json.get('message', "").strip().lower()
    user_id = request.json.get('user_id', "default_user")  

    # First-time user setup
    if user_id not in user_data:
        user_data[user_id] = {"last_emotion": None, "waiting_for_tips": False, "used_tips": []}

    # If user confirms understanding, move on
    if user_message in completion_words:
        user_data[user_id]["waiting_for_tips"] = False
        return jsonify({"response": "I'm glad to help! Do you want to talk about anything else?"})

    # Handle greetings
    if user_message in ["hi", "hello", "hey"]:
        return jsonify({"response": random.choice(greetings)})

    # Handle "yes" responses for tips
    if user_message in ["yes", "sure", "okay", "yeah"]:
        if user_data[user_id]["waiting_for_tips"] and user_data[user_id]["last_emotion"]:
            detected_emotion = user_data[user_id]["last_emotion"]
            available_tips = [tip for tip in tips.get(detected_emotion, []) if tip not in user_data[user_id]["used_tips"]]

            if available_tips:
                selected_tip = random.choice(available_tips)
                user_data[user_id]["used_tips"].append(selected_tip)
                return jsonify({"response": selected_tip})
            else:
                return jsonify({"response": "You've heard all my tips for this. Want to talk about something else? 💙"})

        return jsonify({"response": "Tell me more about how you're feeling first. 💙"})

    # Handle "other tips" request
    if user_message in ["other tips", "more tips", "another tip"]:
        if user_data[user_id]["last_emotion"]:
            detected_emotion = user_data[user_id]["last_emotion"]
            available_tips = [tip for tip in tips.get(detected_emotion, []) if tip not in user_data[user_id]["used_tips"]]

            if available_tips:
                selected_tip = random.choice(available_tips)
                user_data[user_id]["used_tips"].append(selected_tip)
                return jsonify({"response": selected_tip})
            else:
                return jsonify({"response": "I've shared all my tips for this. Maybe we can talk about something else? 💙"})
        return jsonify({"response": "Tell me more about how you're feeling first. 💙"})

    # Detect emotion
    detected_emotion = emotion_analyzer(user_message)[0][0]['label']

    # ✅ Allow updating from positive to negative emotions
    if user_data[user_id]["last_emotion"] in ["joy", "love", "happiness"] and detected_emotion in ["sadness", "anger", "fear"]:
        user_data[user_id]["last_emotion"] = detected_emotion  # Update to negative emotion
    elif detected_emotion != user_data[user_id]["last_emotion"]:
        user_data[user_id]["last_emotion"] = detected_emotion
        user_data[user_id]["used_tips"] = []  # Reset tips

    # Generate response
    bot_response = emotion_responses.get(detected_emotion, "I'm here for you. Want to talk more?")
    user_data[user_id]["waiting_for_tips"] = True  # Activate tip flag for negative emotions

    return jsonify({
        "response": bot_response + (" Would you like some tips?" if detected_emotion in tips else ""),
        "emotion": detected_emotion
    })

if __name__ == "__main__":
    app.run(debug=True)




