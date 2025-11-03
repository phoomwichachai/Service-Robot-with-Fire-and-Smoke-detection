# webhook_userid.py
from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route('/webhook', methods=['POST'])
def webhook():
    data = request.json
    print("📩 Webhook received:", data)

    try:
        user_id = data['events'][0]['source']['userId']
        print("✅ Your userId is:", user_id)
    except Exception as e:
        print("❌ Failed to extract userId:", e)

    return jsonify({"status": "ok"}), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5005, debug=True)