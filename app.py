## On importe les outils nécessaires :Flask → créer l’API,pickle → charger le modèle,pandas → gérer les données
from flask import Flask, request, jsonify
import pickle
import pandas as pd
# CRÉATION DE L’APPLICATION
app = Flask(__name__)


# Charger modèle
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Charger dataset nutrition
df_food = pd.read_csv("healthy_foods.csv")
user_input = request.json["message"].lower()

words = user_input.split()

result = pd.DataFrame()

for word in words:
    temp = df_food[df_food["food_name"].str.contains(word)]
    if not temp.empty:
        result = temp
        break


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

if __name__ == "__main__":
    app.run(debug=True) 

#@app.route("/")
#def home():
#Cette route affiche une page web simple pour interagir avec le chatbot. HTML + JavaScript
#On a intégré du HTML et du JavaScript directement dans Flask pour créer une interface utilisateur simple.
# L’utilisateur peut :
#écrire un message
#cliquer sur “Envoyer”
#voir la réponse instantanément
# Le fetch
#fetch("/chat", {
##Le JavaScript envoie le message à l’API sans recharger la page.
#Ce fichier permet de transformer notre modèle en application web accessible en ligne.
#Il sert d’intermédiaire entre l’utilisateur et le modèle de machine learning.
