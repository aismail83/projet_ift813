
"""
Module: geostatistics
---------------------
Outils pour :
  - charger les données Soil.dat
  - calculer un variogramme empirique
  - ajuster des modèles de variogramme (sphérique, exponentiel)
  - effectuer du krigeage ordinaire

Usage rapide :
    from geostatistics import (
        load_soil_data, empirical_variogram,
        spherical_model, exponential_model,
        fit_variogram_model, ordinary_kriging
    )
"""
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import io


# ==========================
#   Chargement des données
# ==========================

def load_soil_data(filename: str):
    """
    Charge les données de sol (East, North, pH) avec pandas.

    - ignore les 4 premières lignes (titre + méta + en-têtes)
    - lit 7 colonnes numériques
    - renvoie :
        coords : (N, 2) = (East, North)
        pH : (N,) = pH
    """
    df = pd.read_csv(
        filename,
        sep=r"\s+",      # remplace delim_whitespace=True
        header=None,     # pas de header utilisable dans ces lignes
        skiprows=4,      # on saute les 4 premières lignes non numériques
        engine="python",
        encoding="latin1"  # gère le caractère ² sans planter
    )

    # Le fichier a 7 colonnes : East, North, K, log10K, pH, P, log10P
    df.columns = ["East", "North", "K", "log10K", "pH", "P", "log10P"]

    coords = df[["East", "North"]].to_numpy(dtype=float)
    pH = df["pH"].to_numpy(dtype=float)

    return coords, pH

# ============================
#   Variogramme empirique
# ============================

def empirical_variogram(coords: np.ndarray, values: np.ndarray, max_lag: float = None, num_bins: int = 20):
    """Calcule le variogramme empirique isotrope.

    Parameters
    ----------
    coords : np.ndarray
        Coordonnées (N, 2).
    values : np.ndarray
        Valeurs observées (N,).
    max_lag : float, optional
        Distance maximale considérée. Par défaut, moitié de la distance max.
    num_bins : int
        Nombre de classes de distance.

    Returns
    -------
    bin_centers : np.ndarray
        Centres des classes de distance.
    gamma_hat : np.ndarray
        Valeurs du variogramme empirique.
    """
    coords = np.asarray(coords, dtype=float)
    values = np.asarray(values, dtype=float)
    n = len(values)

    dists = []
    sqdiffs = []

    # Calcul de toutes les paires (i < j)
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(coords[i] - coords[j])
            dists.append(d)
            sqdiffs.append((values[i] - values[j]) ** 2)

    dists = np.array(dists)
    sqdiffs = np.array(sqdiffs)

    if max_lag is None:
        max_lag = dists.max() / 2.0

    bins = np.linspace(0.0, max_lag, num_bins + 1)
    gamma = np.zeros(num_bins)
    counts = np.zeros(num_bins)

    for d, sd in zip(dists, sqdiffs):
        if d > max_lag:
            continue
        bin_idx = np.digitize(d, bins) - 1
        if 0 <= bin_idx < num_bins:
            gamma[bin_idx] += sd
            counts[bin_idx] += 1

    # Moyenne par bin
    valid = counts > 0
    gamma[valid] /= (2.0 * counts[valid])
    bin_centers = 0.5 * (bins[:-1] + bins[1:])

    return bin_centers[valid], gamma[valid]


def plot_empirical_variogram(bin_centers: np.ndarray, gamma_hat: np.ndarray, title: str = "Variogramme empirique"):
    """Trace le variogramme empirique."""
    plt.figure(figsize=(6, 4))
    plt.plot(bin_centers, gamma_hat, "o-")
    plt.xlabel("Distance h")
    plt.ylabel("γ̂(h)")
    plt.title(title)
    plt.tight_layout()
    plt.show()


# ============================
#   Modèles de variogramme
# ============================

def spherical_model(h, nugget, sill, range_param):
    """Modèle de variogramme sphérique (isotrope).

    γ(h) = c0 + c * [1.5 (h/a) - 0.5 (h/a)^3],  si h <= a
           c0 + c                               sinon
    """
    h = np.asarray(h, dtype=float)
    gamma = np.empty_like(h)
    mask = h <= range_param
    # h <= a
    hr = h[mask] / range_param
    gamma[mask] = nugget + sill * (1.5 * hr - 0.5 * hr ** 3)
    # h > a
    gamma[~mask] = nugget + sill
    return gamma


def exponential_model(h, nugget, sill, range_param):
    """Modèle de variogramme exponentiel (isotrope).

    γ(h) = c0 + c * (1 - exp(-h / a))
    """
    h = np.asarray(h, dtype=float)
    return nugget + sill * (1.0 - np.exp(-h / range_param))


# ====================================
#   Ajustement de modèle de variogramme
# ====================================

def fit_variogram_model(bin_centers: np.ndarray, empirical: np.ndarray, model_func, initial_params):
    """Ajuste un modèle de variogramme par moindres carrés non linéaires.

    Parameters
    ----------
    bin_centers : np.ndarray
        Distances h_k.
    empirical : np.ndarray
        Variogramme empirique γ̂(h_k).
    model_func : callable
        Fonction de variogramme (spherical_model ou exponential_model).
    initial_params : tuple
        Valeurs initiales (nugget, sill, range).

    Returns
    -------
    params : np.ndarray
        Paramètres ajustés.
    """

    def wrapped_model(h, nugget, sill, range_param):
        return model_func(h, nugget, sill, range_param)

    params, _ = curve_fit(wrapped_model, bin_centers, empirical, p0=initial_params, maxfev=10000)
    return params


# ========================
#   Krigeage ordinaire
# ========================

def ordinary_kriging(coords: np.ndarray, values: np.ndarray, target_coords: np.ndarray, variogram_func, variogram_params):
    """Effectue du krigeage ordinaire pour des points cibles.

    Parameters
    ----------
    coords : np.ndarray
        Coordonnées (N, 2) des points observés.
    values : np.ndarray
        Valeurs observées Z(s_i), taille N.
    target_coords : np.ndarray
        Coordonnées (K, 2) des points de prédiction.
    variogram_func : callable
        Fonction de variogramme γ(h, *params).
    variogram_params : tuple
        Paramètres (nugget, sill, range).

    Returns
    -------
    predictions : np.ndarray
        Prédictions Ŷ(s0_k) pour chaque cible.
    variances : np.ndarray
        Variance de krigeage pour chaque prédiction (optionnelle, approx.).
    """
    coords = np.asarray(coords, dtype=float)
    values = np.asarray(values, dtype=float)
    target_coords = np.asarray(target_coords, dtype=float)

    n = len(values)
    k = target_coords.shape[0]

    predictions = np.zeros(k, dtype=float)
    variances = np.zeros(k, dtype=float)

    # Pré-calcul de la matrice Γ (n x n)
    Gamma = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            h_ij = np.linalg.norm(coords[i] - coords[j])
            Gamma[i, j] = variogram_func(h_ij, *variogram_params)

    # Construction de la matrice augmentée (n+1 x n+1)
    A = np.ones((n + 1, n + 1), dtype=float)
    A[:n, :n] = Gamma
    A[n, n] = 0.0  # coin bas-droit

    # Pour chaque point cible, on construit b et on résout
    for idx in range(k):
        s0 = target_coords[idx]
        gamma0 = np.zeros(n, dtype=float)
        for i in range(n):
            h_i0 = np.linalg.norm(coords[i] - s0)
            gamma0[i] = variogram_func(h_i0, *variogram_params)

        b = np.ones(n + 1, dtype=float)
        b[:n] = gamma0
        b[n] = 1.0

        sol = np.linalg.solve(A, b)
        w = sol[:n]       # poids
        mu = sol[n]       # multiplicateur de Lagrange (non utilisé directement ici)

        predictions[idx] = np.dot(w, values)
        # Variance de krigeage (formule classique)
        variances[idx] = np.dot(w, gamma0) + mu

    return predictions, variances


if __name__ == "__main__":
    # Exemple complet : estimation de variogrammes + krigeage + comparaison des erreurs
    try:
        coords, pH = load_soil_data("Soil.dat")
        print(f"Données Soil chargées : N={len(pH)}")

        # ========================
        # 1. Découpage train / test
        # ========================
        # On utilise 3 points comme test (indices 0, 1, 2) comme demandé
        n = len(pH)
        if n <= 3:
            raise RuntimeError("Pas assez de points dans Soil.dat pour faire un split train/test.")

        test_idx = np.array([0, 1, 2])
        train_mask = np.ones(n, dtype=bool)
        train_mask[test_idx] = False

        coords_train = coords[train_mask]
        pH_train = pH[train_mask]
        coords_test = coords[test_idx]
        pH_test = pH[test_idx]

        # =============================
        # 2. Variogramme empirique (train)
        # =============================
        bin_centers, gamma_hat = empirical_variogram(coords_train, pH_train, num_bins=15)
        plot_empirical_variogram(bin_centers, gamma_hat, title="Variogramme empirique (train)")

        # ============================================
        # 3. Ajustement des modèles exponentiel/sphérique
        # ============================================
        initial = (0.0, gamma_hat.max(), bin_centers.max() / 3.0)

        params_exp = fit_variogram_model(bin_centers, gamma_hat, exponential_model, initial)
        print("Paramètres variogramme exponentiel :", params_exp)

        params_sph = fit_variogram_model(bin_centers, gamma_hat, spherical_model, initial)
        print("Paramètres variogramme sphérique   :", params_sph)

        # ===========================
        # 4. Krigeage sur les points test
        # ===========================
        preds_exp, vars_exp = ordinary_kriging(coords_train, pH_train, coords_test, exponential_model, params_exp)
        preds_sph, vars_sph = ordinary_kriging(coords_train, pH_train, coords_test, spherical_model, params_sph)

        print("Valeurs vraies (pH) sur les 3 points test :", pH_test)
        print("Prédictions (exp)                           :", preds_exp)
        print("Prédictions (sph)                           :", preds_sph)

        # ===============================
        # 5. Erreurs de prédiction et RMSE
        # ===============================
        errors_exp = pH_test - preds_exp
        errors_sph = pH_test - preds_sph

        rmse_exp = np.sqrt(np.mean(errors_exp ** 2))
        rmse_sph = np.sqrt(np.mean(errors_sph ** 2))

        mae_exp = np.mean(np.abs(errors_exp))
        mae_sph = np.mean(np.abs(errors_sph))

        print(f"RMSE variogramme exponentiel : {rmse_exp:.4f}")
        print(f"RMSE variogramme sphérique   : {rmse_sph:.4f}")
        print(f"MAE variogramme exponentiel  : {mae_exp:.4f}")
        print(f"MAE variogramme sphérique    : {mae_sph:.4f}")

        # Petit résumé visuel des erreurs
        labels = ["Exponentiel", "Sphérique"]
        rmse_vals = [rmse_exp, rmse_sph]

        plt.figure(figsize=(5, 4))
        plt.bar(labels, rmse_vals)
        plt.ylabel("RMSE")
        plt.title("Comparaison des erreurs de prédiction (3 points test)")
        plt.tight_layout()
        plt.show()

    except FileNotFoundError:
        print("Aucun fichier Soil.dat trouvé dans le répertoire courant. Exemple non exécuté.")
    except Exception as e:
        print("Erreur lors de l'exemple de geostatistics :", e)
