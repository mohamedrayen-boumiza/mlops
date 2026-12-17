# ===== Lire les runs du TP3 et afficher le meilleur =====
import mlflow
import pandas as pd

pd.set_option("display.width", 200)          # afficher le tableau sur une seule ligne

# Même base que le TP3
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Tous les runs de l'expérience, triés par f1 décroissant
runs = mlflow.search_runs(
    experiment_names=["churn-prediction"],
    order_by=["metrics.f1 DESC"])

colonnes = ["tags.mlflow.runName", "params.n_estimators", "params.max_depth",
            "metrics.accuracy", "metrics.f1"]
print(runs[colonnes].to_string(index=False))

best = runs.iloc[0]                          # première ligne = meilleur run
print()
print("Meilleur run :", best["tags.mlflow.runName"], "| id :", best["run_id"][:8], "...")
