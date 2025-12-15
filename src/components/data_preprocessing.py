import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pickle, os
from src.logger import logger


class DataPreprocessing:
    def preprocess(self, path):
        logger.info("Starting preprocessing")
        df = pd.read_csv(path)


        X = df.drop('Selling_Price', axis=1)
        y = df['Selling_Price']


        cat_cols = X.select_dtypes(include='object').columns
        num_cols = X.select_dtypes(exclude='object').columns


        preprocessor = ColumnTransformer([
        ('cat', OneHotEncoder(drop='first'), cat_cols),
        ('num', 'passthrough', num_cols)
        ])


        X_processed = preprocessor.fit_transform(X)


        os.makedirs('artifacts', exist_ok=True)
        pickle.dump(preprocessor, open('artifacts/preprocessor.pkl', 'wb'))


        logger.info("Preprocessing completed")
        return X_processed, y