import pyautogui
import os
import warnings
import base64
import datetime
import cv2
import numpy as np
import wikipedia
from flask import Flask, request, jsonify
from fer.fer import FER

 # Correct import

# Hide TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings("ignore")

app = Flask(__name__)

# ------------------- WIKIPEDIA SEARCH -------------------
@app.route("/wiki", methods=["GET"])
def wiki_search():
    query = request.args.get("q")
    if not query:
        return jsonify({"error": "Missing query"}), 400

    try:
        # Try to get a short Wikipedia summary
        summary = wikipedia.summary(query, sentences=2, auto_suggest=False, redirect=True)
        return jsonify({"answer": summary})
    except wikipedia.DisambiguationError as e:
        return jsonify({"answer": f"That topic is ambiguous. Try one of these: {', '.join(e.options[:5])}."})
    except wikipedia.PageError:
        return jsonify({"answer": "Sorry, I couldn’t find anything on that topic."})
    except Exception as e:
        return jsonify({"error": f"Wikipedia lookup failed: {str(e)}"}), 500


# ------------------- AI CHAT REPLIES -------------------
@app.route("/ai", methods=["POST"])
def ai_reply():
    data = request.get_json()
    user_query = data.get("text", "").lower()

    if "time" in user_query:
        now = datetime.datetime.now().strftime("%I:%M %p")
        return jsonify({"answer": f"The current time is {now}."})
    elif "date" in user_query:
        today = datetime.datetime.now().strftime("%A, %B %d, %Y")
        return jsonify({"answer": f"Today's date is {today}."})
    elif "your name" in user_query:
        return jsonify({"answer": "I am your AI-powered assistant."})
    elif "hello" in user_query or "hi" in user_query:
        return jsonify({"answer": "Hello! How can I help you today?"})
    else:
        # Fallback response
        return jsonify({"answer": "Sorry, I don’t have data for that yet."})


# ------------------- EMOTION DETECTION -------------------
@app.route("/emotion", methods=["POST"])
def detect_emotion():
    """Handles emotion detection from a base64 image."""
    try:
        data = request.get_json()
        if not data or "image_b64" not in data:
            return jsonify({"error": "Missing image data"}), 400

        # Decode base64 image
        img_bytes = base64.b64decode(data["image_b64"])
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        detector = FER(mtcnn=True)
        result = detector.detect_emotions(frame)

        if result:
            emotion, score = max(result[0]['emotions'].items(), key=lambda x: x[1])
            return jsonify({"emotion": emotion, "confidence": round(score, 2)})
        else:
            return jsonify({"emotion": "neutral", "confidence": 0.0})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ------------------- SCREENSHOT CAPTURE -------------------
@app.route("/screenshot", methods=["POST"])
def screenshot():
    """Captures and saves an image from the webcam."""
    try:
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return jsonify({"error": "Failed to capture image"}), 500

        filename = "server_screenshot.png"
        cv2.imwrite(filename, frame)
        return jsonify({"saved": filename})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ------------------- MAIN -------------------
if __name__ == "__main__":
    # Run the server on localhost:5000
    app.run(host="127.0.0.1", port=5000, debug=False)
