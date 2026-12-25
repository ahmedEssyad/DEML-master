import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from preparation import CAT, CIBLE, GRAINE, NUM, RACINE, charger, creer_pipeline, niveaux

d = charger()
X, y = d[NUM + CAT], niveaux(d[CIBLE])
Xa, Xt, ya, yt = train_test_split(X, y, test_size=0.2, stratify=y, random_state=GRAINE)
g = GridSearchCV(creer_pipeline(LogisticRegression(max_iter=5000)), {"modele__C": [0.1, 1, 10, 100, 1000]},
                 cv=StratifiedKFold(5, shuffle=True, random_state=GRAINE), scoring="f1_macro", n_jobs=4).fit(Xa, ya)
p = g.predict(Xt)
print(len(d), len(Xa), len(Xt), y.value_counts().to_dict(), g.best_params_)
print(f"CV F1 {g.best_score_:.3f} | train F1 {f1_score(ya, g.predict(Xa), average='macro'):.3f}"
      f" | test F1 {f1_score(yt, p, average='macro'):.3f} | test accuracy {accuracy_score(yt, p):.3f}")
joblib.dump(g.best_estimator_, RACINE / "models/modele.joblib")
