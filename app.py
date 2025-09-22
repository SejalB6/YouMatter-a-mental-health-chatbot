import torch
from flask import Flask, render_template, request, jsonify
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from flask_cors import CORS  

app = Flask(__name__)  
CORS(app)  # Allow frontend to access backend

# Load pre-trained DialoGPT model
model = GPT2LMHeadModel.from_pretrained("microsoft/DialoGPT-medium")
tokenizer = GPT2Tokenizer.from_pretrained("microsoft/DialoGPT-medium")

# ✅ Predefined chatbot responses (fallback)
responses = {
    "hi": "Hello! 😊 How are you feeling today?",
    "hello": "Hey there! How's your day going?",
    "i am sad": "I'm sorry to hear that. Do you want to talk about what's on your mind? 💙",
    "i am anxious": "I understand. Try taking deep breaths. Would you like some relaxation tips? 💆‍♀️",
    "i feel lonely": "You're not alone. I'm here for you. Want to talk about it?",
    "bye": "Take care! I'm always here if you need to talk. 💙",
}

# Chat history persistence
chat_history_ids = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    global chat_history_ids  # Keep track of chat history
    
    user_message = request.json.get('message', "").strip().lower()

    # ✅ If user message is predefined, return the predefined response
    if user_message in responses:
        return jsonify({"response": responses[user_message]})

    # ✅ Otherwise, use DialoGPT model to generate a response
    new_input_ids = tokenizer.encode(user_message + tokenizer.eos_token, return_tensors='pt')

    if chat_history_ids is None:
        chat_history_ids = new_input_ids
    else:
        chat_history_ids = torch.cat([chat_history_ids, new_input_ids], dim=-1)

    bot_output = model.generate(
        chat_history_ids,
        max_length=1000,
        pad_token_id=tokenizer.eos_token_id,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        do_sample=True
    )

    bot_response = tokenizer.decode(bot_output[:, chat_history_ids.shape[-1]:][0], skip_special_tokens=True)

    chat_history_ids = bot_output  # Update chat history

    return jsonify({"response": bot_response})

if __name__ == "__main__":
    app.run(debug=True)





