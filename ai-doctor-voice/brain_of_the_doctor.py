# ==============================
# 🧠 AI Doctor Image Analyzer
# ==============================

import os
import base64
from groq import Groq

# =====================================
# 🔐 Load API Key (Make sure .env exists)
# =====================================
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("❌ GROQ_API_KEY not found. Set it in .env or environment variables.")

# =====================================
# 🖼 Encode Image to Base64
# =====================================
def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

# =====================================
# 🤖 Analyze Image with Groq Vision Model
# =====================================
def analyze_image_with_query(query, model, image_path):
    client = Groq(api_key=GROQ_API_KEY)

    encoded_image = encode_image(image_path)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": query},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{encoded_image}"
                    },
                },
            ],
        }
    ]

    response = client.chat.completions.create(
        model=model,
        messages=messages
    )

    return response.choices[0].message.content


# =====================================
# 🚀 MAIN EXECUTION
# =====================================
if __name__ == "__main__":
    query = "Is there something wrong with my face?"
    model = "meta-llama/llama-4-scout-17b-16e-instruct"
    image_path = "acne.jpg"

    print("\n🩺 AI Doctor Image Analysis Starting...\n")

    result = analyze_image_with_query(query, model, image_path)

    print("\n👨‍⚕ Doctor Response:\n")
    print(result)