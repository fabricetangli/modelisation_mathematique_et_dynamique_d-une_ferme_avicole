import numpy as np
import argparse
import csv
import os
import matplotlib.pyplot as plt

# --- 1. PARAMÈTRES DU SYSTÈME (À stocker dans la base de données) ---

# Caractéristiques du bâtiment et de l'air
SURFACE_MUR_M2 = 800  # Surface totale des murs/toit (m²)
COEFFICIENT_ISOLATION_U = 0.5  # Coefficient U (W/m².°C). Plus faible = mieux isolé.
CHALEUR_SPECIFIQUE_AIR = 1000 # J/(kg.°C)
DENSITE_AIR = 1.2          # kg/m³

# Seuils de confort et limites sanitaires
TEMP_CONFORT_C = 22      # Température intérieure idéale visée (°C)
TEMP_MIN_VENTILATION = 18 # Température minimale pour démarrer la ventilation
SEUIL_NH3_PPM = 25       # Concentration maximale tolérée d'Ammoniac (ppm)

# Paramètres zootechniques (Dépend du poids et de la souche)
COEFF_CHALEUR_METABO = 5.0 # Coefficient (W/kg de biomasse) pour la production de chaleur (varie avec l'âge)
COEFF_PROD_NH3 = 0.0001    # Taux de production d'NH3 par kg de biomasse par heure (kg/kg.h)


# --- 2. FONCTION DE MODÉLISATION DU BILAN ET DE LA VENTILATION ---

def calculer_bilan_thermique_et_ventilation(
    poids_moyen_kg,
    nombre_oiseaux,
    temp_ext_c,
    temp_int_actuelle_c
):
    """
    Simule les flux thermiques et détermine le besoin de ventilation et chauffage.
    """
    
    # ----------------------------------------------------
    # A. CALCUL DES GAINS DE CHALEUR (Q_animaux)
    # ----------------------------------------------------
    
    # Biomasse totale (dépend de la sortie de Gompertz)
    biomasse_totale_kg = poids_moyen_kg * nombre_oiseaux
    
    # Chaleur produite par les animaux (Q_animaux) [Watts]
    Q_animaux = biomasse_totale_kg * COEFF_CHALEUR_METABO
    
    # ----------------------------------------------------
    # B. CALCUL DES PERTES DE CHALEUR (Q_pertes)
    # ----------------------------------------------------
    
    # Pertes par conduction à travers les murs et le toit (Q_pertes_conduction)
    # Nécessite un différentiel de température (T_int - T_ext)
    perte_par_conduction = COEFFICIENT_ISOLATION_U * SURFACE_MUR_M2 * \
                            (temp_int_actuelle_c - temp_ext_c)
    
    # Pertes par ventilation (Q_ventilation_minimale)
    # On commence par déterminer la ventilation minimale nécessaire pour la qualité de l'air (NH3)
    
    # Taux de production d'ammoniac (kg/h)
    taux_prod_nh3_kg_h = biomasse_totale_kg * COEFF_PROD_NH3
    
    # Débit volumique minimal (V_dot_min) pour maintenir l'NH3 sous le seuil
    # On suppose que la concentration extérieure d'NH3 est négligeable (0 ppm)
    # Conversion ppm en kg/m³ complexe, on utilise une approximation basée sur des ratios de dilution
    
    # Débit d'air minimal nécessaire pour la qualité de l'air (m³/h)
    V_dot_min_m3_h = taux_prod_nh3_kg_h / (SEUIL_NH3_PPM * 1.5e-9) # 1.5e-9 est un facteur de conversion simplifié
    
    # Perte de chaleur causée par ce débit minimal (Q_ventilation) [Watts]
    Q_ventilation_min = (V_dot_min_m3_h / 3600) * DENSITE_AIR * \
                        CHALEUR_SPECIFIQUE_AIR * (temp_int_actuelle_c - temp_ext_c)
    
    # Pertes totales (sans compter le chauffage)
    Q_pertes_totales = perte_par_conduction + Q_ventilation_min
    
    # ----------------------------------------------------
    # C. BILAN ET DÉTERMINATION DU BESOIN EN CHAUFFAGE OU VENTILATION
    # ----------------------------------------------------
    
    # Bilan thermique net (sans chauffage) [Watts]
    bilan_net = Q_animaux - Q_pertes_totales
    
    Q_chauffage_necessaire = 0
    Q_ventilation_suppl = 0
    T_int_predite_next = temp_int_actuelle_c # À affiner avec la résolution temporelle
    
    if bilan_net < 0:
        # Perte de chaleur nette -> Besoin de chauffage
        Q_chauffage_necessaire = abs(bilan_net)
        decision = "Chauffage requis"
        
    elif bilan_net > 0 and temp_int_actuelle_c > TEMP_CONFORT_C:
        # Gain de chaleur nette et T° est trop chaude -> Besoin de ventilation supplémentaire
        Q_ventilation_suppl = bilan_net
        # Calculer le débit de ventilation additionnel pour évacuer ce surplus Q_ventilation_suppl
        debit_suppl_m3_h = Q_ventilation_suppl * 3600 / (DENSITE_AIR * CHALEUR_SPECIFIQUE_AIR * (temp_int_actuelle_c - temp_ext_c))
        V_dot_total_m3_h = V_dot_min_m3_h + debit_suppl_m3_h
        decision = "Ventilation supplémentaire requise"
        
    else:
        # Le système est en équilibre ou se réchauffera légèrement sans intervention
        decision = "Équilibre thermique atteint"
        V_dot_total_m3_h = V_dot_min_m3_h
        
    return {
        "Q_animaux": Q_animaux,
        "Q_pertes_totales": Q_pertes_totales,
        "Bilan_Net": bilan_net,
        "Debit_Ventilation_Minimal_m3_h": V_dot_min_m3_h,
        "Q_chauffage_necessaire_W": Q_chauffage_necessaire,
        "Debit_Ventilation_Total_m3_h": V_dot_min_m3_h + (debit_suppl_m3_h if 'debit_suppl_m3_h' in locals() else 0),
        "Decision": decision,
        "T_int_predite_estimation": T_int_predite_next # Pour la simulation dans une boucle
    }

# --- 3. INTERFACE UTILISATEUR ET EXEMPLES ---
PARAMS_EXEMPLE = {
    'poids_moyen_kg': 2.8,   # kg (sortie du modèle Gompertz)
    'nombre_oiseaux': 20000,
    'temp_ext_c': 5,         # °C
    'temp_int_actuelle_c': 20 # °C
}


def _write_csv(path, records):
    out_dir = os.path.dirname(path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # header
        writer.writerow(['cle', 'valeur'])
        for k, v in records.items():
            writer.writerow([k, v])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Calcul du bilan thermique et ventilation')
    parser.add_argument('--poids', type=float, help='Poids moyen par oiseau (kg)')
    parser.add_argument('--nombre', type=int, help='Nombre d\'oiseaux')
    parser.add_argument('--text', type=float, help='Température extérieure (°C)')
    parser.add_argument('--tint', type=float, help='Température intérieure actuelle (°C)')
    parser.add_argument('--out', type=str, help='Chemin pour sauvegarder le résultat en CSV')
    parser.add_argument('--example', action='store_true', help='Utiliser un scénario d\'exemple')
    parser.add_argument('--plot', action='store_true', help='Afficher et/ou sauvegarder un graphe résumé du bilan')

    args = parser.parse_args()

    try:
        if args.example:
            params = PARAMS_EXEMPLE
            print('Mode EXEMPLE: utilisation des paramètres prédéfinis')
        elif args.poids is not None or args.nombre is not None or args.text is not None or args.tint is not None:
            # require all CLI params when any provided
            if not (args.poids is not None and args.nombre is not None and args.text is not None and args.tint is not None):
                raise SystemExit('Quand vous fournissez des paramètres en CLI, fournissez --poids, --nombre, --text et --tint')
            params = {
                'poids_moyen_kg': args.poids,
                'nombre_oiseaux': args.nombre,
                'temp_ext_c': args.text,
                'temp_int_actuelle_c': args.tint
            }
        else:
            # interactive mode
            print('\n=== Interface interactive Bilan thermique ===')
            poids = float(input('Entrez poids moyen par oiseau (kg), ex 2.8: '))
            nombre = int(input('Entrez nombre d\'oiseaux, ex 20000: '))
            text = float(input('Entrez température extérieure (°C), ex 5: '))
            tint = float(input('Entrez température intérieure actuelle (°C), ex 20: '))
            params = {
                'poids_moyen_kg': poids,
                'nombre_oiseaux': nombre,
                'temp_ext_c': text,
                'temp_int_actuelle_c': tint
            }

        # Exécuter le calcul
        resultat = calculer_bilan_thermique_et_ventilation(
            params['poids_moyen_kg'], params['nombre_oiseaux'], params['temp_ext_c'], params['temp_int_actuelle_c']
        )

        # Affichage
        print("\n--- RÉSULTAT DU BILAN THERMIQUE ---")
        for key, value in resultat.items():
            if isinstance(value, float):
                print(f"{key}: {value:,.2f}")
            else:
                print(f"{key}: {value}")

        print(f"\nConclusion: {resultat['Decision']}")

        # Sauvegarde CSV optionnelle
        if args.out:
            _write_csv(args.out, resultat)
            print(f"Résultat sauvegardé dans {args.out}")

        # Afficher / sauvegarder graphe résumé
        if args.plot:
            # Sélectionner quelques grandeurs numériques à afficher
            keys = [
                'Q_animaux', 'Q_pertes_totales', 'Bilan_Net', 'Q_chauffage_necessaire_W',
                'Debit_Ventilation_Minimal_m3_h', 'Debit_Ventilation_Total_m3_h'
            ]
            labels = []
            values = []
            for k in keys:
                if k in resultat:
                    labels.append(k)
                    try:
                        values.append(float(resultat[k]))
                    except Exception:
                        values.append(0.0)

            if values:
                plt.figure(figsize=(8,4))
                plt.bar(labels, values)
                plt.xticks(rotation=45, ha='right')
                plt.ylabel('Valeur (W ou m3/h selon clé)')
                plt.title('Résumé du bilan thermique')
                plt.tight_layout()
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