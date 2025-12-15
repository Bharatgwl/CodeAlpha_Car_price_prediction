from src.components.data_preprocessing import DataPreprocessing
from src.components.model_trainer import ModelTrainer
from src.components.model_evaluator import ModelEvaluator
from src.logger import logger


if __name__ == '__main__':
    logger.info("Car Price Prediction pipeline started")


    X, y = DataPreprocessing().preprocess('data/car data.csv')
    model, X_test, y_test = ModelTrainer().train(X, y)
    score = ModelEvaluator().evaluate(model, X_test, y_test)


    logger.info(f"Pipeline completed with R2 score: {score}")