import numpy as np
from scipy.optimize import curve_fit
import argparse
import csv
import os
import matplotlib.pyplot as plt

# ============================================================
# 1. DÉFINITION DE LA FONCTION DE GOMPERTZ
# ============================================================
def fonction_gompertz(t, A, k, t_i):
    """
    Modèle de Gompertz pour la croissance.
    t: Âge en jours
    A: Poids asymptotique maximum (g)
    k: Taux de croissance intrinsèque (intensité)
    t_i: Âge au point d'inflexion (où le taux de croissance commence à ralentir)
    """
    return A * np.exp(-np.exp(k * (t_i - t)))


# ============================================================
# 2. FONCTION DE PRÉDICTION PRINCIPALE
# ============================================================
def predire_croissance(parametres_souche, age_debut, age_fin):
    """
    Génère une courbe de croissance prédite pour une période donnée.
    
    Supporte plusieurs formes de `parametres_souche`:
    - tuple/list de 3 scalaires: `(A, k, t_i)` (comportement historique)
    - dict avec clés `'A'`, `'k'`, `'t_i'` où chaque valeur peut être scalaire ou tableau
    - callable `f(t)` qui renvoie `(A, k, t_i)` pour un âge `t`

    Les valeurs scalaires seront étendues sur toute la période; les tableaux
    doivent être de la même longueur que la série d'âges.
    """

    # Créer la série d'âges (en jours)
    jours = np.arange(age_debut, age_fin + 1)
    n = len(jours)

    # Helper pour convertir une valeur scalaire ou tableau en array de longueur n
    def to_array(val):
        if np.isscalar(val):
            return np.full(n, val, dtype=float)
        arr = np.asarray(val, dtype=float)
        if arr.shape == ():  # scalar-like
            return np.full(n, float(arr), dtype=float)
        if arr.shape[0] != n:
            raise ValueError(f"Tableau de paramètres de longueur {arr.shape[0]} incompatible avec {n} jours")
        return arr

    # Cas callable: on calcule pour chaque jour
    if callable(parametres_souche):
        A_list = []
        k_list = []
        t_i_list = []
        for t in jours:
            A_t, k_t, t_i_t = parametres_souche(t)
            A_list.append(A_t)
            k_list.append(k_t)
            t_i_list.append(t_i_t)
        A_arr = np.asarray(A_list, dtype=float)
        k_arr = np.asarray(k_list, dtype=float)
        t_i_arr = np.asarray(t_i_list, dtype=float)
    else:
        # Extraire A, k, t_i depuis tuple/list ou dict
        if isinstance(parametres_souche, dict):
            A_val = parametres_souche.get('A')
            k_val = parametres_souche.get('k')
            t_i_val = parametres_souche.get('t_i')
        else:
            try:
                A_val, k_val, t_i_val = parametres_souche
            except Exception:
                raise ValueError("parametres_souche doit être un tuple/list de 3 éléments, un dict ou un callable")

        A_arr = to_array(A_val)
        k_arr = to_array(k_val)
        t_i_arr = to_array(t_i_val)

    # Calculer le poids prédit pour chaque jour (fonction vectorisée)
    poids_predit = fonction_gompertz(jours, A_arr, k_arr, t_i_arr)

    # Préparer le résultat pour l'API (Frontend)
    resultat = {
        "jours": jours.tolist(),
        "poids_predit_g": poids_predit.tolist()
    }

    return resultat


# ============================================================
# 3. FONCTION D'ANALYSE (parsing)
# ============================================================
def _parse_number_or_list(s):
    """
    Parse une chaîne en scalaire (float) ou liste de floats (séparés par des virgules).
    Exemples valides:
    - '3800' -> 3800.0
    - '3800,3800,3800' -> [3800.0, 3800.0, 3800.0]
    """
    s = s.strip()
    if not s:
        raise ValueError("Entrée vide")
    if ',' in s:
        parts = [p.strip() for p in s.split(',') if p.strip()]
        return [float(p) for p in parts]
    return float(s)



# 4. CONSTANTES ET EXEMPLES

PARAMETRES_SOUCHE_EXEMPLE = (3800, 0.08, 25)
AGE_DEBUT = 1
AGE_FIN = 45


# ============================================================
# 5. PROGRAMME PRINCIPAL (CLI)
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Gompertz growth model - CLI')
    parser.add_argument('--A', type=str, help='A (poids asymptotique) comme nombre ou liste CSV')
    parser.add_argument('--k', type=str, help='k (taux) comme nombre ou liste CSV')
    parser.add_argument('--t_i', type=str, help="t_i (âge d'inflexion) comme nombre ou liste CSV")
    parser.add_argument('--age-debut', type=int, help='Âge début (int)')
    parser.add_argument('--age-fin', type=int, help='Âge fin (int)')
    parser.add_argument('--out', type=str, help='Chemin fichier de sortie CSV')
    parser.add_argument('--example', action='store_true', help='Utiliser des paramètres d\'exemple')
    parser.add_argument('--plot', action='store_true', help='Afficher et/ou sauvegarder le graphe (PNG)')

    args = parser.parse_args()

    try:
        if args.example:
            # Mode example
            params = PARAMETRES_SOUCHE_EXEMPLE
            age_debut = AGE_DEBUT
            age_fin = AGE_FIN
            print(f"Mode EXEMPLE: A={params[0]}, k={params[1]}, t_i={params[2]}, âges {age_debut}-{age_fin}")

        elif args.A or args.k or args.t_i or args.age_debut or args.age_fin:
            # Mode CLI non-interactif: tous les paramètres doivent être fournis
            if not (args.A and args.k and args.t_i and args.age_debut is not None and args.age_fin is not None):
                raise SystemExit(
                    'Quand vous fournissez des paramètres en ligne de commande, '
                    'fournissez --A, --k, --t_i, --age-debut et --age-fin'
                )

            A_val = _parse_number_or_list(args.A)
            k_val = _parse_number_or_list(args.k)
            t_i_val = _parse_number_or_list(args.t_i)

            age_debut = args.age_debut
            age_fin = args.age_fin

            if np.isscalar(A_val) and np.isscalar(k_val) and np.isscalar(t_i_val):
                params = (A_val, k_val, t_i_val)
            else:
                params = {'A': A_val, 'k': k_val, 't_i': t_i_val}

        else:
            # Mode interactif
            print('\n=== Interface interactive Gompertz ===')
            A_in = input('Entrez A (poids asymptotique) — nombre ou liste csv: ')
            k_in = input('Entrez k (taux de croissance) — nombre ou liste csv: ')
            t_i_in = input("Entrez t_i (âge d'inflexion) — nombre ou liste csv: ")
            age_debut_in = input('Entrez âge début (entier, ex: 1): ')
            age_fin_in = input('Entrez âge fin (entier, ex: 45): ')

            A_val = _parse_number_or_list(A_in)
            k_val = _parse_number_or_list(k_in)
            t_i_val = _parse_number_or_list(t_i_in)

            age_debut = int(age_debut_in)
            age_fin = int(age_fin_in)

            if np.isscalar(A_val) and np.isscalar(k_val) and np.isscalar(t_i_val):
                params = (A_val, k_val, t_i_val)
            else:
                params = {'A': A_val, 'k': k_val, 't_i': t_i_val}

        # Exécuter la prédiction
        res = predire_croissance(params, age_debut, age_fin)

        # Affichage des résultats
        print('\n=== Résultat ===')
        print(f"Jours: {len(res['jours'])}, Poids min: {min(res['poids_predit_g']):.3f} g, "
              f"Poids max: {max(res['poids_predit_g']):.3f} g")
        print('\nPremiers 10 jours:')
        for j, p in zip(res['jours'][:10], res['poids_predit_g'][:10]):
            print(f"  Jour {j}: {p:.3f} g")

        # Sauvegarder en CSV si demandé
        if args.out:
            out_dir = os.path.dirname(args.out)
            if out_dir and not os.path.exists(out_dir):
                os.makedirs(out_dir)
            with open(args.out, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['jour', 'poids_g'])
                for j, p in zip(res['jours'], res['poids_predit_g']):
                    writer.writerow([j, p])
            print(f"\n✓ Sortie enregistrée dans: {args.out}")

        # Afficher / sauvegarder le graphe si demandé
        if args.plot:
            jours = np.array(res['jours'])
            poids = np.array(res['poids_predit_g'])
            plt.figure()
            plt.plot(jours, poids, marker='o')
            plt.xlabel('Jour')
            plt.ylabel('Poids (g)')
            plt.title('Courbe de croissance Gompertz')
            plt.grid(True)
            if args.out:
                png = os.path.splitext(args.out)[0] + '.png'
                plt.savefig(png, dpi=150)
                print(f"Graphique enregistré dans {png}")
            plt.show()

    except SystemExit as se:
        if isinstance(se.code, str):
            print(f"Erreur: {se.code}")
        raise
    except Exception as e:
        print(f"Erreur: {e}")
