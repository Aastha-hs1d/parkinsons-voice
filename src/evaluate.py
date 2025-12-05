from sklearn.metrics import accuracy_score, roc_auc_score
from src.dataset import load_metadata, build_feature_matrix
from src.models.classical import load_model

def eval_model(model_path='models/rf_joblib.pkl', meta_csv='data/raw/metadata.csv'):
    df = load_metadata(meta_csv)
    X, y = build_feature_matrix(df)
    model = load_model(model_path)

    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]

    print("Accuracy:", accuracy_score(y, preds))
    print("AUC:", roc_auc_score(y, probs))

if __name__ == '__main__':
    eval_model()
