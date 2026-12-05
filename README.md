<<<<<<< HEAD
# RADIOLOGYAI — Application Streamlit

## 1. Contenu
- `app.py` : application complète avec authentification et permissions par rôle.
- `assets/profil_medecin.webp` : portrait fourni.
- `assets/hero_poumon.jpg` : visuel pulmonaire extrait de la maquette.
- `requirements.txt` : dépendances Python.
- `radiologyai.db` : créée automatiquement au premier lancement.

## 2. Installation (Windows / PowerShell)
```powershell
cd RADIOLOGYAI_Application
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 3. Ajouter le modèle
Copier le modèle entraîné depuis Colab dans l'un de ces emplacements :
- `modele_vgg16.keras`
- `artifacts/model.keras`
- `artifacts/modele_vgg16.keras`

Le modèle doit être celui du notebook : VGG16, image 224x224, `preprocess_input` VGG16, sortie sigmoid (0=NORMAL, 1=PNEUMONIA).

## 4. Lancer
```powershell
streamlit run app.py
```

## 5. Comptes de démonstration
- Administrateur : `admin` / `Admin@2026`
- Radiologue : `medecin` / `Medecin@2026`
- Opérateur : `operateur` / `Operateur@2026`

Changez les mots de passe avant toute utilisation réelle. Les comptes sont créés au premier lancement seulement.

## 6. Permissions
- Administrateur : gestion des comptes, rôles, paramètres et audit.
- Radiologue / Médecin : validation/correction, dossiers et historique médicaux.
- Opérateur : création d'analyses, galerie et consultation des analyses qu'il a créées.

## Avertissement
Prototype pédagogique. Ne pas utiliser avec des données de santé réelles ou pour prendre une décision clinique sans audit de sécurité, validation clinique, conformité réglementaire, contrôle d'accès serveur, chiffrement, sauvegardes et supervision médicale.
=======
# RadiologyAI
Plateforme intelligente de radiologie basée sur le Deep Learning (VGG16), avec analyse des radiographies pulmonaires, validation médicale et gestion sécurisée des utilisateurs.
>>>>>>> 924eaf7d434f0c661c81703661b80d2303bd397e
