from flask import Flask, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

# Charger modèle
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Charger dataset nutrition
df_food = pd.read_csv("healthy_foods.csv")
df_food["food_name"] = df_food["food_name"].str.lower()

# Réponses chatbot
responses = {
    "greeting": "Bonjour je suis Aminadi Bot, ton assistant nutritionnel. Donne-moi un aliment je te donne ses caractéristiques!",
    "thanks": "Avec plaisir",
    "help": "Essaie un aliment comme avocado"
}

#  PAGE WEB (INTERFACE)
@app.route("/")
def home():
    return """
    <h1>Aminadi Bot </h1>
    <p>"Bonjour je suis Aminadi Bot, ton assistant nutritionnel. Donne-moi un aliment je te donne ses caractéristiques!" :</p>
    <input id="msg" type="text">
    <button onclick="send()">Envoyer</button>
    <p id="response"></p>

    <script>
    function send() {
        let message = document.getElementById("msg").value;

        fetch("/chat", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({message: message})
        })
        .then(res => res.json())
        .then(data => {
            document.getElementById("response").innerText = data.response;
        });
    }
    </script>
    """

#  ROUTE TEST (optionnel)
@app.route("/test")
def test():
    return "API fonctionne "

#  ROUTE CHAT
@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json["message"].lower()

    result = df_food[df_food["food_name"].str.contains(user_input)]

    if not result.empty:
        row = result.iloc[0]
        return jsonify({
            "response": f"""
Aliment: {row['food_name']}
Calories: {row['calories']}
Protéines: {row['protein_g']} g
Lipides: {row['fat_g']} g
Glucides: {row['carbs_g']} g
"""
        })

    vect = vectorizer.transform([user_input])
    pred = model.predict(vect)[0]

    return jsonify({
        "response": responses.get(pred, "Je ne comprends pas")
    })

import os

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))