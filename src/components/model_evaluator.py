from sklearn.metrics import r2_score, mean_absolute_error
from src.logger import logger


class ModelEvaluator:
    def evaluate(self, model, X_test, y_test):
        preds = model.predict(X_test)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        logger.info(f"R2 Score: {r2}, MAE: {mae}")
        return r2