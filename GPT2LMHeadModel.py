from transformers import GPT2LMHeadModel

model_path = "microsoft/DialoGPT-medium"
model = GPT2LMHeadModel.from_pretrained(model_path)
print("Model loaded successfully!")
