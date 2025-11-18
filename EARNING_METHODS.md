# Earning Methods for AI Project

This document outlines various earning methods with code snippets and instructions on how to apply them to your AI projects.

## 1. $15 - Basic Data Labeling Service

**Description:** Offer simple data labeling services for machine learning datasets.

**Code Snippet:**
```python
import pandas as pd

def label_data(data_file, output_file):
    # Load dataset
    df = pd.read_csv(data_file)
    
    # Basic labeling logic
    def apply_label(row):
        if row['value'] > 50:
            return 'high'
        elif row['value'] > 20:
            return 'medium'
        else:
            return 'low'
    
    df['label'] = df.apply(apply_label, axis=1)
    df.to_csv(output_file, index=False)
    return df

# Usage
label_data('input_data.csv', 'labeled_data.csv')
```

**How to Apply:**
- Use this script to process client datasets
- Customize labeling criteria based on project requirements
- Charge $15 per hour for basic labeling tasks
- Can be integrated with your AI project for preprocessing

---

## 2. $20 - Text Classification API

**Description:** Build a simple text classification service using machine learning.

**Code Snippet:**
```python
from flask import Flask, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

app = Flask(__name__)

# Load pre-trained model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

@app.route('/classify', methods=['POST'])
def classify_text():
    data = request.json
    text = data.get('text', '')
    
    # Transform and predict
    text_vectorized = vectorizer.transform([text])
    prediction = model.predict(text_vectorized)[0]
    confidence = max(model.predict_proba(text_vectorized)[0])
    
    return jsonify({
        'category': prediction,
        'confidence': float(confidence)
    })

if __name__ == '__main__':
    app.run(port=5000)
```

**How to Apply:**
- Deploy as a microservice for text categorization
- Charge $20 per 1000 API calls
- Integrate with your AI project for sentiment analysis or topic classification
- Can be used for spam detection, content moderation, etc.

---

## 3. $50 - Custom ChatBot Development

**Description:** Create custom chatbots for businesses using NLP libraries.

**Code Snippet:**
```python
import openai
from flask import Flask, request, jsonify

app = Flask(__name__)
openai.api_key = 'your-api-key-here'

class CustomChatBot:
    def __init__(self, system_prompt):
        self.system_prompt = system_prompt
        self.conversation_history = []
    
    def chat(self, user_message):
        self.conversation_history.append({
            'role': 'user',
            'content': user_message
        })
        
        response = openai.ChatCompletion.create(
            model='gpt-3.5-turbo',
            messages=[
                {'role': 'system', 'content': self.system_prompt}
            ] + self.conversation_history
        )
        
        assistant_message = response.choices[0].message.content
        self.conversation_history.append({
            'role': 'assistant',
            'content': assistant_message
        })
        
        return assistant_message

# Initialize bot
bot = CustomChatBot('You are a helpful customer service assistant.')

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    user_message = data.get('message', '')
    response = bot.chat(user_message)
    return jsonify({'response': response})

if __name__ == '__main__':
    app.run(port=5001)
```

**How to Apply:**
- Create custom chatbots for small businesses
- Charge $50 per bot setup
- Customize system prompts based on industry
- Add to your AI project as a customer service module
- Can be extended with custom training data

---

## 4. $60 - Image Recognition Service

**Description:** Provide image classification and object detection services.

**Code Snippet:**
```python
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
from flask import Flask, request, jsonify
import json

app = Flask(__name__)

# Load pre-trained model
model = models.resnet50(pretrained=True)
model.eval()

# Load ImageNet class labels
with open('imagenet_classes.json', 'r') as f:
    class_labels = json.load(f)

# Image preprocessing
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

@app.route('/recognize', methods=['POST'])
def recognize_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    image_file = request.files['image']
    image = Image.open(image_file).convert('RGB')
    
    # Preprocess and predict
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0)
    
    with torch.no_grad():
        output = model(input_batch)
    
    # Get top 5 predictions
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top5_prob, top5_catid = torch.topk(probabilities, 5)
    
    results = []
    for i in range(top5_prob.size(0)):
        results.append({
            'class': class_labels[top5_catid[i].item()],
            'confidence': float(top5_prob[i].item())
        })
    
    return jsonify({'predictions': results})

if __name__ == '__main__':
    app.run(port=5002)
```

**How to Apply:**
- Offer image recognition as a service
- Charge $60 per 500 image analyses
- Use for product categorization, quality control, or content moderation
- Integrate with your AI project for visual data processing
- Can be customized for specific domains (medical imaging, fashion, etc.)

---

## General Implementation Tips

1. **Start Small:** Begin with the $15-$20 services to build your portfolio
2. **Scale Up:** As you gain experience, move to more complex $50-$60 services
3. **Combine Services:** Bundle multiple services for higher value offerings
4. **Documentation:** Always provide clear API documentation for clients
5. **Testing:** Ensure all code is thoroughly tested before deployment
6. **Monitoring:** Implement logging and monitoring for production services
7. **Security:** Always validate inputs and use environment variables for API keys

## Requirements

```bash
# Install required packages
pip install pandas scikit-learn flask torch torchvision pillow openai
```

## Next Steps

1. Choose which earning method(s) fit your skills and resources
2. Set up the development environment
3. Customize the code snippets for your specific use case
4. Test thoroughly with sample data
5. Deploy to a cloud platform (AWS, Google Cloud, Heroku, etc.)
6. Market your services on freelancing platforms
7. Gather feedback and iterate

## Support

For questions or contributions, please open an issue in this repository.
