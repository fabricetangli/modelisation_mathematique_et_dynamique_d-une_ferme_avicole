import numpy as np
from scipy.integrate import odeint
import pandas as pd
import argparse
import csv
import os
import matplotlib.pyplot as plt

# ============================================================
# 1. DÉFINITION DU SYSTÈME D'ÉQUATIONS SIR
# ============================================================
def modele_sir(y, t, N, beta, gamma):
    """
    Système d'équations différentielles du modèle SIR.
    y: vecteur de l'état actuel (S, I, R)
    t: temps (jour)
    N: Population totale
    beta: Taux de transmission
    gamma: Taux de retrait
    """
    S, I, R = y
    
    # Équation pour les Susceptibles
    dSdt = -beta * S * I / N
    
    # Équation pour les Infectés
    dIdt = beta * S * I / N - gamma * I
    
    # Équation pour les Retirés
    dRdt = gamma * I
    
    return dSdt, dIdt, dRdt

# ============================================================
# 2. FONCTION DE SIMULATION
# ============================================================
def simuler_sir(N, I0, R0, beta, gamma, duree_jours):
    """
    Exécute la simulation SIR.
    """
    # Conditions initiales: S = N - I0 - R0, I=I0, R=R0
    S0 = N - I0 - R0
    y0 = S0, I0, R0
    
    # Période de temps de la simulation (jours)
    t = np.linspace(0, duree_jours, duree_jours) 
    
    # Résolution numérique des équations différentielles
    ret = odeint(modele_sir, y0, t, args=(N, beta, gamma))
    S, I, R = ret.T # Transposition pour obtenir les séries de S, I, R
    
    # Préparation des résultats pour l'API
    resultat_df = pd.DataFrame({
        'Jour': t.astype(int),
        'Susceptibles': S.astype(int),
        'Infectes': I.astype(int),
        'Retires': R.astype(int)
    })
    
    return resultat_df.to_dict('records')

# ============================================================
# 3. CONSTANTES ET EXEMPLES
# ============================================================
N_TOTAL = 20000  # Nombre total d'oiseaux dans le poulailler
I_INITIAL = 5    # Nombre initial d'infectés (le foyer)
R_INITIAL = 0    # Nombre initial de retirés
BETA_TRANSMISSION = 0.25 # Taux de transmission
GAMMA_RETRAIT = 0.05   # Taux de retrait (Exemple: 1/20 -> 20 jours d'infection)
DUREE_SIMULATION = 100 # Jours

# ============================================================
# 4. PROGRAMME PRINCIPAL (CLI)
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SIR epidemic model - CLI')
    parser.add_argument('--N', type=int, help='Population totale')
    parser.add_argument('--I0', type=int, help='Nombre initial d\'infectés')
    parser.add_argument('--R0', type=int, help='Nombre initial de retirés')
    parser.add_argument('--beta', type=float, help='Taux de transmission')
    parser.add_argument('--gamma', type=float, help='Taux de retrait')
    parser.add_argument('--duree', type=int, help='Durée de simulation (jours)')
    parser.add_argument('--out', type=str, help='Chemin fichier de sortie CSV')
    parser.add_argument('--example', action='store_true', help='Utiliser des paramètres d\'exemple')
    parser.add_argument('--plot', action='store_true', help='Afficher et/ou sauvegarder les courbes S/I/R')

    args = parser.parse_args()

    try:
        if args.example:
            # Mode example
            N = N_TOTAL
            I0 = I_INITIAL
            R0 = R_INITIAL
            beta = BETA_TRANSMISSION
            gamma = GAMMA_RETRAIT
            duree = DUREE_SIMULATION
            print(f"Mode EXEMPLE: N={N}, I0={I0}, R0={R0}, beta={beta}, gamma={gamma}, duree={duree} jours")

        elif args.N or args.I0 or args.R0 or args.beta or args.gamma or args.duree:
            # Mode CLI non-interactif: tous les paramètres doivent être fournis
            if not (args.N is not None and args.I0 is not None and args.R0 is not None and 
                    args.beta is not None and args.gamma is not None and args.duree is not None):
                raise SystemExit(
                    'Quand vous fournissez des paramètres en ligne de commande, '
                    'fournissez --N, --I0, --R0, --beta, --gamma et --duree'
                )
            N = args.N
            I0 = args.I0
            R0 = args.R0
            beta = args.beta
            gamma = args.gamma
            duree = args.duree

        else:
            # Mode interactif
            print('\n=== Interface interactive SIR ===')
            N = int(input('Entrez N (population totale, ex: 20000): '))
            I0 = int(input('Entrez I0 (infectés initiaux, ex: 5): '))
            R0 = int(input('Entrez R0 (retirés initiaux, ex: 0): '))
            beta = float(input('Entrez beta (taux de transmission, ex: 0.25): '))
            gamma = float(input('Entrez gamma (taux de retrait, ex: 0.05): '))
            duree = int(input('Entrez durée (jours, ex: 100): '))

        # Exécuter la simulation
        resultats = simuler_sir(N, I0, R0, beta, gamma, duree)

        # Affichage des résultats
        print('\n=== Résultat ===')
        print(f"Simulation SIR: Population={N}, I0={I0}, R0={R0}, beta={beta}, gamma={gamma}")
        print('\nPremiers 10 jours:')
        for record in resultats[:10]:
            print(f"  Jour {record['Jour']}: S={record['Susceptibles']}, I={record['Infectes']}, R={record['Retires']}")

        # Sauvegarder en CSV si demandé
        if args.out:
            out_dir = os.path.dirname(args.out)
            if out_dir and not os.path.exists(out_dir):
                os.makedirs(out_dir)
            with open(args.out, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['jour', 'susceptibles', 'infectes', 'retires'])
                for record in resultats:
                    writer.writerow([record['Jour'], record['Susceptibles'], record['Infectes'], record['Retires']])
            print(f"\n✓ Sortie enregistrée dans: {args.out}")

        # Afficher / sauvegarder graphe S/I/R si demandé
        if args.plot:
            jours = [r['Jour'] for r in resultats]
            S = [r['Susceptibles'] for r in resultats]
            I = [r['Infectes'] for r in resultats]
            R = [r['Retires'] for r in resultats]
            plt.figure()
            plt.plot(jours, S, label='Susceptibles')
            plt.plot(jours, I, label='Infectes')
            plt.plot(jours, R, label='Retires')
            plt.xlabel('Jour')
            plt.ylabel('Nombre')
            plt.title('Simulation SIR')
            plt.legend()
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