# Réflexion — Module MLOps

## TP4 — Registry de modèles et API FastAPI

**Comment désigner officiellement le modèle à utiliser ?**
On l'enregistre dans le Registry MLflow sous un nom (`churn-model`) : chaque enregistrement crée une
version numérotée (1, 2, …) et rien n'est jamais écrasé. L'alias `champion` est une étiquette posée sur
la version officielle ; on la charge avec l'adresse stable `models:/churn-model@champion`, sans connaître
ni le numéro de version ni l'identifiant du run.

**Comment une application peut-elle utiliser le modèle ?**
Le modèle est exposé par une API FastAPI. Une application envoie une requête `POST /predict` avec un
client au format JSON et reçoit la prédiction (`churn` = 1 ou 0, plus un message). Pydantic vérifie les
données avant d'appeler le modèle : une donnée invalide (âge « abc », abonnement « Gold ») renvoie un
code 422. La route `GET /health` permet de vérifier que le service est en vie.

**Que se passe-t-il quand on change de champion ?**
On déplace l'alias `champion` vers une autre version (une seule ligne : promotion ou retour arrière),
puis on redémarre l'API, qui recharge le modèle au démarrage. Ni le code de l'API ni celui des
applications clientes ne change.

**Limite observée :** le Registry est stocké dans `mlflow.db`, qui reste sur ma machine. Un camarade
qui clone le dépôt récupère les scripts mais pas le catalogue ; il doit relancer `register_model.py`.
En entreprise, on utiliserait un serveur MLflow central partagé.
