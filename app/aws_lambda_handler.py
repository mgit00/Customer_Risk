from utils.schemas import ModelParamsBasemodel

from src.api import automatic_training


def lambda_handler(event, context): 
    default_call= ModelParamsBasemodel()

    result =automatic_training(default_call)

    return {'status_code': 200, 'body': 'checked and retrained model if data drifted too much'}


lambda_handler(1,1)
# python -m utils.aws_lambda_handler