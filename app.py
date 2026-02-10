import os
from flask import Flask

app = Flask(__name__)

@app.route('/')
def hello():
    return "VeriShield AI Backend is Running!"

if __name__ == "__main__":
    # Cloud Run expects the app to listen on PORT
    port = int(os.environ.get("PORT", 8080))
    app.run(host='0.0.0.0', port=port)
