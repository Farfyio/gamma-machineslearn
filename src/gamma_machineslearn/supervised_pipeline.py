from dataclasses import dataclass, field
from typing import Any

import numpy as np
from .evaluation import evaluate_predictions
from .models import ModelFactory
from .preprocessing import build_preprocessor

@dataclass
class SupervisedAnomalyDetectionExperiment:

    model_factory: ModelFactory = field(default_factory = ModelFactory)
    preprocessor: Any = field(default_factory = build_preprocessor)
    def run(
        self,
        x_train,
        y_train,
        x_test,
        model_name,
        model_params = None,
        y_test = None,
    ):
        model_params = model_params or {}
        x_train = np.asarray(x_train)
        y_train = np.asarray(y_train)
        x_test = np.asarray(x_test)

        x_train_transformed = self.preprocessor.fit_transform(x_train)
        x_test_transformed = self.preprocessor.transform(x_test)

        model = self.model_factory.create(model_name, **model_params)
        print(f"Running experiment with model: {model}")
        # Train the model on the training data, with the 0 and 1 classifiers
        y_train_binary = np.where(y_train == -1, 1, 0)
        model.fit(x_train_transformed, y_train_binary)

        #These two will make sure that the predictions are in the right format for the evaluation metrics
        binary_prediction = model.predict(x_test_transformed)
        predictions = np.where(binary_prediction == 1, -1, 1)

        #These will evaulate the predictions and return the metrics
        metrics = evaluate_predictions(predictions=predictions,
                                        y_true=y_test)

        return{
            "model": model,
            "predictions": predictions,
            "metrics": metrics,
            "x_train_transformed": x_train_transformed,
            "x_test_transformed": x_test_transformed,
        }

