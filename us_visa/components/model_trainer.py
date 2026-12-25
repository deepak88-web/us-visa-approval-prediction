import json
import os
import sys
from importlib import import_module
from typing import Tuple

import numpy as np
from imblearn.combine import SMOTEENN
from imblearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from us_visa.exception import USvisaException
from us_visa.logger import logging
from us_visa.utils.main_utils import load_numpy_array_data, read_yaml_file, load_object, save_object
from us_visa.entity.config_entity import ModelTrainerConfig
from us_visa.entity.artifact_entity import DataTransformationArtifact, ModelTrainerArtifact, ClassificationMetricArtifact
from us_visa.entity.estimator import USvisaModel


def load_class(module: str, name: str) -> type:
    return getattr(import_module(module), name)


class ModelTrainer:
    def __init__(self, data_transformation_artifact: DataTransformationArtifact,
                 model_trainer_config: ModelTrainerConfig):
        """
        :param data_transformation_artifact: Output reference of data transformation artifact stage
        :param model_trainer_config: Configuration for model training
        """
        self.data_transformation_artifact = data_transformation_artifact
        self.model_trainer_config = model_trainer_config

    def select_best_model(self, x_train: np.ndarray, y_train: np.ndarray) -> Tuple[object, dict]:
        """
        Method Name :   select_best_model
        Description :   Grid-searches every model in the model config. SMOTEENN is a pipeline
                        step, so it only ever resamples the training part of each fold and
                        the validation part keeps its natural class distribution.

        Output      :   Returns the best model, refitted on the full resampled training set,
                        and a report of the cross-validation scores
        On Failure  :   Write an exception log and then raise an exception
        """
        try:
            config = read_yaml_file(self.model_trainer_config.model_config_file_path)
            search_config = config["grid_search"]
            search_class = load_class(search_config["module"], search_config["class"])

            best_search = None
            candidates = {}
            for model_config in config["model_selection"].values():
                name = model_config["class"]
                model = load_class(model_config["module"], name)(**model_config["params"])
                pipeline = Pipeline([
                    ("resample", SMOTEENN(sampling_strategy="minority", random_state=42)),
                    ("model", model),
                ])
                param_grid = {
                    f"model__{param}": values
                    for param, values in model_config["search_param_grid"].items()
                }
                search = search_class(pipeline, param_grid, **search_config["params"])
                search.fit(x_train, y_train)

                candidates[name] = {
                    "cv_score": float(search.best_score_),
                    "params": {k.removeprefix("model__"): v for k, v in search.best_params_.items()},
                }
                logging.info(f"{name}: {candidates[name]}")
                if best_search is None or search.best_score_ > best_search.best_score_:
                    best_search = search

            # Resampling is only needed for fitting, so keep just the classifier.
            best_model = best_search.best_estimator_.named_steps["model"]
            report = {
                "best_model": type(best_model).__name__,
                "cv_scoring": search_config["params"]["scoring"],
                "cv_score": float(best_search.best_score_),
                "candidates": candidates,
            }
            return best_model, report
        except Exception as e:
            raise USvisaException(e, sys) from e

    @staticmethod
    def evaluate_on_test(model: object, x_test: np.ndarray, y_test: np.ndarray) -> ClassificationMetricArtifact:
        """
        Method Name :   evaluate_on_test
        Description :   Scores the model on the untouched test set. The positive class is Denied (1).
        """
        y_pred = model.predict(x_test)
        return ClassificationMetricArtifact(
            f1_score=float(f1_score(y_test, y_pred)),
            precision_score=float(precision_score(y_test, y_pred)),
            recall_score=float(recall_score(y_test, y_pred)),
            accuracy_score=float(accuracy_score(y_test, y_pred)),
            roc_auc_score=float(roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])),
        )

    def initiate_model_trainer(self, ) -> ModelTrainerArtifact:
        """
        Method Name :   initiate_model_trainer
        Description :   This function initiates a model trainer steps

        Output      :   Returns model trainer artifact
        On Failure  :   Write an exception log and then raise an exception
        """
        logging.info("Entered initiate_model_trainer method of ModelTrainer class")
        try:
            train_arr = load_numpy_array_data(file_path=self.data_transformation_artifact.transformed_train_file_path)
            test_arr = load_numpy_array_data(file_path=self.data_transformation_artifact.transformed_test_file_path)

            best_model, report = self.select_best_model(train_arr[:, :-1], train_arr[:, -1])
            if report["cv_score"] < self.model_trainer_config.expected_score:
                raise Exception(
                    f"Best cross-validated score {report['cv_score']:.3f} is below the "
                    f"minimum of {self.model_trainer_config.expected_score}"
                )

            metric_artifact = self.evaluate_on_test(best_model, test_arr[:, :-1], test_arr[:, -1])

            preprocessing_obj = load_object(file_path=self.data_transformation_artifact.transformed_object_file_path)
            usvisa_model = USvisaModel(preprocessing_object=preprocessing_obj,
                                       trained_model_object=best_model)
            save_object(self.model_trainer_config.trained_model_file_path, usvisa_model)

            metrics_file_path = self.model_trainer_config.metrics_file_path
            os.makedirs(os.path.dirname(metrics_file_path), exist_ok=True)
            with open(metrics_file_path, "w") as metrics_file:
                json.dump({**report, "test": vars(metric_artifact)}, metrics_file, indent=2)

            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path=self.model_trainer_config.trained_model_file_path,
                metric_artifact=metric_artifact,
                metrics_file_path=metrics_file_path,
            )
            logging.info(f"Model trainer artifact: {model_trainer_artifact}")
            return model_trainer_artifact
        except Exception as e:
            raise USvisaException(e, sys) from e
