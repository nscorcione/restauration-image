# Restauration d'image par gradient conjugué

Bureau d'études Ma316 « Généralisation de l'algorithme du gradient conjugué »,
fait en groupe à l'IPSA (décembre 2025).

**Équipe :** Elyn Piot, Eva Ramos, Etienne Roumiguier, Noa Scorcione,
Lucas Verleyen, Adam Zerhouni.

![Avant / après : un avion effacé de la photo](images/avant_apres_paf.jpg)

## En deux mots

On efface une zone d'une image (un graffiti, un avion, une tache sur une vieille
photo) en la reconstruisant à partir des pixels qui l'entourent. Le remplissage
se calcule en résolvant un grand système linéaire avec la méthode du gradient
conjugué.

## Comment ça marche

1. **On trace un masque.** On peint à la souris la zone à effacer. Les pixels de
   cette zone deviennent les inconnues du problème.
2. **On impose un remplissage lisse.** Chaque pixel inconnu doit valoir la moyenne
   de ses 4 voisins (c'est la condition « laplacien nul »), et les pixels autour du
   masque gardent leur valeur d'origine. On obtient une équation par pixel
   inconnu, donc un système linéaire avec autant d'inconnues que de pixels effacés.
3. **On le résout par gradient conjugué.** C'est une méthode itérative : on part
   d'une zone noire et on corrige la solution à chaque itération, en suivant une
   direction de descente, jusqu'à ce que l'erreur passe sous un seuil. On le fait
   séparément pour les canaux bleu, vert et rouge.
4. **On optimise.** Au lieu de travailler sur toute l'image, on ne garde que le
   rectangle qui entoure le masque (plus 3 pixels de marge). Sur l'image du
   graffiti, le temps de calcul passe d'environ 45 secondes à 2 secondes.

## Version technique

L'image est une matrice `F` (m × n) et le masque une matrice `M` de 0 et de 1.
Le laplacien discret s'écrit `ΔX ≈ Lm X + X Ln`, où `Lm` et `Ln` sont des
matrices tridiagonales (−2 sur la diagonale, 1 juste au-dessus et en dessous).

Le problème devient une équation de type Sylvester :

```
(Lm X + X Ln) ⊙ M = R      avec   R = −(Lm (F⊙K) + (F⊙K) Ln) ⊙ M,   K = 1 − M
```

On la résout par gradient conjugué avec le produit scalaire de Frobenius
`⟨U, V⟩ = tr(Uᵀ V)`, et on s'arrête quand la direction de descente vérifie
`‖d‖ < ε` ou après un nombre maximal d'itérations.

Le rapport contient aussi la partie théorique : l'équation d'Euler-Lagrange à
plusieurs variables, la convexité de la fonctionnelle, et la justification de
l'algorithme. Le même solveur sert à calculer un potentiel électrostatique
(équation de Poisson) et à insérer une image dans une autre en mélangeant leurs
gradients.

## Résultats

- Graffitis supprimés sur un mur, en noir et blanc puis en couleur.
- Un avion effacé d'une photo de 1920 × 1080 (image ci-dessus), avec ε = 1 et
  500 itérations.
- Une vieille photo abîmée restaurée. C'est aussi là qu'on voit la limite de la
  méthode : sur une veste en tweed, la texture disparaît et la zone est floutée.
  On peut d'ailleurs s'en servir pour flouter un visage.

## Ce que j'en retiens

- La méthode marche très bien sur des fonds réguliers (ciel, mur, eau), mais elle
  ne sait pas recréer une texture : elle ne fait que lisser.
- Réduire la taille du problème compte autant que l'algorithme lui-même : le
  passage au rectangle autour du masque a tout changé sur le temps de calcul.
- Le même outil mathématique (un laplacien et un solveur itératif) sert aussi
  bien en électrostatique qu'en traitement d'image.

## Lancer le code

```
pip install -r requirements.txt
```

`Ma316_BE_main.py` est découpé en cellules (`#%%`), à lancer une par une, par
exemple dans Spyder ou VS Code.

Commandes dans les fenêtres OpenCV :
- tracé du masque : clic gauche maintenu pour peindre, **Entrée** pour valider ;
- masque en polygone : clic pour placer les points, **Entrée** pour remplir,
  **Retour arrière** pour enlever le dernier point, **Espace** pour terminer ;
- recadrage : tracer un rectangle, puis **Entrée**.

Les résultats sont enregistrés à côté du script (`result_*.jpg`).

## Données

Le dossier `data/` contient tout ce que le script utilise :

- `graffiti.jpg` : suppression des graffitis (noir et blanc, couleur, version
  optimisée) ;
- `PAF.png` : photo 1920 × 1080 de la Patrouille de France, dont on efface un avion ;
- `orig1.jpg` : vieille photo abîmée, pour la restauration et le floutage ;
- `piscine.jpg` et `ours.jpg` : transfert de l'ours dans la piscine
  (`transfert_zone_couleur`) ;
- `mur.png`, `grad_F.png` et `ipsa.png` : insertion d'une note manuscrite et du
  logo IPSA sur un mur en briques avec la méthode du gradient dominant
  (`transfert_zone_couleur_mixed`) ;
- `R.npy` : distribution de charges (512 × 512, valeurs −1, 0 et 1) pour le calcul
  du potentiel électrostatique ;
- `aigle.jpg` : autre image à insérer, utilisée dans le rapport avec un tableau de
  Magritte (le tableau n'est pas inclus).

La cellule « Potentiel électrique avec tracé manuel » n'a besoin d'aucun fichier :
on dessine les charges à la souris.

## Fichiers

- `Ma316_BE_lib.py` : gradient conjugué, matrices laplaciennes, tracé du masque et
  fonctions de restauration.
- `Ma316_BE_main.py` : les différentes applications du BE.
- `rapport.pdf` : le rapport complet.

Une démo interactive est disponible sur mon site : https://nscorcione.github.io
