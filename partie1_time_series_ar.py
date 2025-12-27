
"""
Module: time_series_ar
----------------------
Outils pour :
  - charger les données IBM
  - tester (visuellement) la stationnarité
  - ajuster un modèle AR(p) avec estimateur MAP (ridge)
  - choisir le meilleur ordre p
  - générer des prédictions et une série synthétique

Usage rapide (dans un notebook ou un autre script) :
    from time_series_ar import (
        load_ibm_data, check_stationarity,
        ar_model_map, predict_ar, find_best_order
    )

    prices = load_ibm_data("IBM.txt")
    diff_prices = check_stationarity(prices)
    best_p, errors = find_best_order(diff_prices, max_order=20)
"""

import numpy as np
import matplotlib.pyplot as plt


# ==========================
#   Chargement des données
# ==========================

def load_ibm_data(filename: str) -> np.ndarray:
    """
    Charge les prix IBM à partir d'un fichier texte ou CSV.

    - Si le fichier est une seule colonne de nombres : np.loadtxt
    - Si le fichier a un header/plusieurs colonnes (ex: Date,High,Low,Close),
      on utilise np.genfromtxt et on prend la 2ᵉ colonne (indice 1) par défaut.
    """
    try:
        # Cas simple : une seule colonne, pas de header
        data = np.loadtxt(filename)
        return data.astype(float)
    except ValueError:
        # Cas CSV avec header, ex: Date,High,...
        data = np.genfromtxt(filename, delimiter=",", skip_header=1)
        # Si plusieurs colonnes, on prend la colonne 1 (High)
        if data.ndim == 1:
            series = data
        else:
            series = data[:, 1]  # colonne 'High' (index 1)
        return series.astype(float)


# =========================================
#   Test (simple) de stationnarité visuelle
# =========================================

def moving_average(x: np.ndarray, window: int = 50) -> np.ndarray:
    """Calcule une moyenne mobile simple.

    Parameters
    ----------
    x : np.ndarray
        Série temporelle.
    window : int
        Taille de la fenêtre de moyenne mobile.

    Returns
    -------
    np.ndarray
        Série lissée (plus courte que la série d'origine).
    """
    if window <= 1:
        return x.copy()
    kernel = np.ones(window) / float(window)
    return np.convolve(x, kernel, mode="valid")


def check_stationarity(data: np.ndarray, window: int = 50, show_plot: bool = True) -> np.ndarray:
    """Test visuel de stationnarité et différenciation de la série.

    - Affiche la série brute et sa moyenne mobile.
    - Retourne la série différenciée (Y_t = X_t - X_{t-1}).

    Parameters
    ----------
    data : np.ndarray
        Série de prix (ou log-prix).
    window : int
        Fenêtre pour la moyenne mobile.
    show_plot : bool
        Si True, affiche le graphique.

    Returns
    -------
    np.ndarray
        Série différenciée (data[1:] - data[:-1]).
    """
    data = np.asarray(data, dtype=float)

    if show_plot:
        plt.figure(figsize=(10, 5))
        plt.plot(data, label="Série brute")
        ma = moving_average(data, window=window)
        # Décale la moyenne mobile pour bien visualiser
        offset = len(data) - len(ma)
        plt.plot(range(offset, offset + len(ma)), ma, label=f"Moyenne mobile ({window})")
        plt.legend()
        plt.title("Test de stationnarité (série + moyenne mobile)")
        plt.xlabel("Temps")
        plt.ylabel("Valeur")
        plt.tight_layout()
        plt.show()

    # Différenciation (utile pour rendre la série plus stationnaire)
    diff_data = np.diff(data)
    return diff_data


# ================================
#   Construction de la matrice X
# ================================

def build_design_matrix(y: np.ndarray, order: int):
    """Construit la matrice de régression pour un AR(order).

    X_t = [y_{t-1}, ..., y_{t-order}]

    Parameters
    ----------
    y : np.ndarray
        Série (déjà stationnaire ou différenciée).
    order : int
        Ordre du modèle AR.

    Returns
    -------
    X : np.ndarray
        Matrice (N - order, order).
    target : np.ndarray
        Vecteur des valeurs cibles (y[order:]).
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    if order < 1 or order >= n:
        raise ValueError("order doit être >= 1 et < len(y)")

    X = []
    target = []
    for t in range(order, n):
        # [y_{t-1}, ..., y_{t-order}] (ordre décroissant)
        X.append(y[t - order:t][::-1])
        target.append(y[t])
    return np.array(X), np.array(target)


# ===============================================
#   Ajustement AR(p) avec estimateur MAP (ridge)
# ===============================================

def ar_model_map(data: np.ndarray, order: int, lambda_reg: float = 0.1):
    """Ajuste un modèle AR(order) avec estimateur MAP (ridge).

    On suppose un prior gaussien sur les coefficients :
        a ~ N(0, tau^2 I)
    et on obtient :
        a_MAP = (X^T X + lambda I)^{-1} X^T y

    Parameters
    ----------
    data : np.ndarray
        Série stationnaire (par ex. rendements ou différences).
    order : int
        Ordre AR(p).
    lambda_reg : float
        Paramètre de régularisation (lambda).

    Returns
    -------
    theta : np.ndarray
        Coefficients AR estimés (taille = order).
    mse_train : float
        MSE sur les données utilisées pour l'apprentissage.
    y_pred : np.ndarray
        Prédictions one-step-ahead sur l'échantillon d'apprentissage.
    y_target : np.ndarray
        Cibles correspondantes (data[order:]).
    """
    X, y_target = build_design_matrix(data, order)
    # Ridge : (X^T X + lambda I)^(-1) X^T y
    XT_X = X.T @ X
    n_params = XT_X.shape[0]
    A = XT_X + lambda_reg * np.eye(n_params)
    b = X.T @ y_target
    theta = np.linalg.solve(A, b)

    y_pred = X @ theta
    mse_train = float(np.mean((y_target - y_pred) ** 2))
    return theta, mse_train, y_pred, y_target


# ============================
#   Prédiction avec AR(theta)
# ============================

def predict_ar(data: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Prédictions one-step-ahead d'un AR(theta).

    Parameters
    ----------
    data : np.ndarray
        Série utilisée pour construire les retards (taille >= ordre).
    theta : np.ndarray
        Coefficients AR (taille = ordre).

    Returns
    -------
    np.ndarray
        Prédictions one-step pour data[order:].
    """
    data = np.asarray(data, dtype=float)
    order = len(theta)
    if order < 1 or order >= len(data):
        raise ValueError("len(theta) doit être >=1 et < len(data)")

    preds = []
    for t in range(order, len(data)):
        x_t = data[t - order:t][::-1]  # [y_{t-1}, ..., y_{t-order}]
        preds.append(np.dot(theta, x_t))
    return np.array(preds)


# =========================================
#   Recherche du meilleur ordre AR(p)
# =========================================

def find_best_order(data: np.ndarray, max_order: int = 20, lambda_reg: float = 0.1):
    """Cherche le meilleur ordre AR(p) selon l'erreur quadratique moyenne.

    On coupe la série en :
        - 80% pour l'entraînement
        - 20% pour la validation

    Pour chaque p dans [1, max_order], on :
        - ajuste AR(p) sur l'entraînement
        - calcule la MSE sur la validation

    Parameters
    ----------
    data : np.ndarray
        Série stationnaire (ou différenciée).
    max_order : int
        Ordre AR maximal testé.
    lambda_reg : float
        Coefficient de régularisation pour l'estimateur MAP.

    Returns
    -------
    best_p : int
        Ordre AR optimal (minimisant la MSE de validation).
    errors : dict
        Dictionnaire {p: mse_val}.
    """
    data = np.asarray(data, dtype=float)
    n = len(data)
    if n < 10:
        raise ValueError("La série est trop courte pour une recherche d'ordre fiable.")

    train_size = int(0.8 * n)
    train_data = data[:train_size]
    val_data = data[train_size:]

    errors = {}
    best_p = None
    best_mse = np.inf

    for order in range(1, max_order + 1):
        # On vérifie que l'ordre est compatible avec la taille de l'échantillon
        if order >= len(train_data) or order >= len(val_data):
            continue

        theta, mse_train, _, _ = ar_model_map(train_data, order, lambda_reg=lambda_reg)

        # MSE sur validation : on prédit val_data[order:] à partir de val_data
        val_preds = predict_ar(val_data, theta)
        mse_val = float(np.mean((val_data[order:] - val_preds) ** 2))
        errors[order] = mse_val

        if mse_val < best_mse:
            best_mse = mse_val
            best_p = order

    if best_p is None:
        raise RuntimeError("Impossible de trouver un ordre valide.")

    return best_p, errors


# ======================================
#   Fonctions utilitaires de visualisation
# ======================================

def plot_preds_vs_true(true_vals: np.ndarray, preds: np.ndarray, title: str = "Prédictions vs valeurs réelles"):
    """Trace les valeurs réelles et prédites sur le même graphique."""
    plt.figure(figsize=(10, 4))
    plt.plot(true_vals, label="Réel")
    plt.plot(preds, label="Prédit")
    plt.title(title)
    plt.xlabel("Temps")
    plt.ylabel("Valeur")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_error_hist(errors: np.ndarray, bins: int = 30, title: str = "Histogramme des erreurs"):
    """Trace l'histogramme des erreurs de prédiction."""
    plt.figure(figsize=(6, 4))
    plt.hist(errors, bins=bins, density=True)
    plt.title(title)
    plt.xlabel("Erreur")
    plt.ylabel("Densité")
    plt.tight_layout()
    plt.show()


def reconstruct_prices_from_diffs(base_price: float, diffs: np.ndarray) -> np.ndarray:
    """Reconstruit une série de prix à partir d'un prix initial et d'une série de différences.

    Parameters
    ----------
    base_price : float
        Prix de départ (par ex. prix[p]).
    diffs : np.ndarray
        Série de différences (par ex. prédictions AR sur diff_prices).

    Returns
    -------
    np.ndarray
        Série de prix reconstruite de longueur len(diffs) + 1.
    """
    prices = [float(base_price)]
    for d in diffs:
        prices.append(prices[-1] + float(d))
    return np.array(prices)


if __name__ == "__main__":
    # Exemple complet d'utilisation (il faut avoir un fichier IBM.txt dans le même dossier)
    try:
        # 1. Chargement et tracé des données d'origine
        prices = load_ibm_data("IBM.txt")
        print(f"Série IBM chargée, n={len(prices)}")

        plt.figure(figsize=(10, 4))
        plt.plot(prices, label="Prix IBM (origine)")
        plt.title("Série temporelle des prix IBM")
        plt.xlabel("Temps")
        plt.ylabel("Prix")
        plt.legend()
        plt.tight_layout()
        plt.show()

        # 2. Test visuel et différenciation (pour stationnarité)
        diff_prices = check_stationarity(prices, window=50, show_plot=True)

        # 3. Recherche du meilleur ordre AR(p)
        best_p, errs = find_best_order(diff_prices, max_order=20, lambda_reg=0.1)
        print("Meilleur ordre AR(p) trouvé :", best_p)
        print("MSE de validation par ordre :", errs)

        # 4. Ajustement final sur toute la série différenciée
        theta, mse_train, y_pred, y_target = ar_model_map(diff_prices, best_p, lambda_reg=0.1)
        print("Theta (coefficients AR) :", theta)
        print("MSE train :", mse_train)

        # 5. Visualisation des prédictions vs série différenciée réelle
        plot_preds_vs_true(y_target, y_pred, title=f"AR({best_p}) sur la série différenciée (train)")

        # 6. Histogramme des erreurs de prédiction sur la série différenciée
        errors = y_target - y_pred
        plot_error_hist(errors, title="Erreurs de prédiction (série différenciée, train)")

        # 7. Reconstruction d'une série de prix synthétiques à partir des prédictions AR
        #    On aligne la première prédiction de diff (index best_p) avec le prix prices[best_p].
        base_price = prices[best_p]
        synthetic_prices = reconstruct_prices_from_diffs(base_price, y_pred)

        # Segment de prix réels correspondant pour comparaison
        real_segment = prices[best_p:best_p + len(synthetic_prices)]

        # 8. Tracé des prix réels vs prix synthétiques générés par le modèle AR
        plt.figure(figsize=(10, 4))
        plt.plot(real_segment, label="Prix IBM réel")
        plt.plot(synthetic_prices, label=f"Prix IBM synthétiques AR({best_p})")
        plt.xlabel("Temps (segment aligné)")
        plt.ylabel("Prix")
        plt.title("Données d'origine vs données synthétisées par le modèle AR")
        plt.legend()
        plt.tight_layout()
        plt.show()

    except FileNotFoundError:
        print("Aucun fichier IBM.txt trouvé dans le répertoire courant. Exemple non exécuté.")
