

import logging 
from utils.schemas import CustomerAttributes
from pipeline.models import FNN
from utils.constants import ModelSettings

import pandas as pd 
import torch 
import cloudpickle


class Predict: 
    '''
    this class does prediction for already trained model
    '''
    def __init__(self) -> None:
        self.logger= logging.getLogger('main_logger')


    def prediction(self, customer: CustomerAttributes) -> str: 
        '''
        this does prediction for a customer to see if the application will be approved or not 
        '''
        ### take in customer basemodel and turn in to pd dataframe 
        x= pd.DataFrame([customer.model_dump()])

        # transform x with the already created pipeline 
        with open('dataset/processed/x_pipeline.pkl', 'rb') as filename: 
            pipeline = cloudpickle.load(filename)

        x= pipeline.transform(x) # all unused columsn get dropped along the way 
        x= torch.tensor(x.values, dtype = torch.float32) # make into tensor  # TODO place on gpu if wanted 

        ### now, do predict on x 
        # load model 
        # load in fnn model first only # TODO 
        location = './data_saved/trained_models/fnn/model.pt'
        loaded_model_state  = torch.load(location, weights_only = False )
        # model args contain info about the model from modelbasemodel 
        # this is loaded in as basemodel instance 


        ### define model 
        model = FNN(input_size = ModelSettings.input_size, 
                    hidden_sizes = loaded_model_state['args'].hidden_sizes, 
                    output_size = ModelSettings.output_size)
        # load in state dict 
        model.load_state_dict(loaded_model_state['model_state_dict'])
        # place model in eval mode 
        model.eval()
        


        ### do prediction for model 
        pred = model(x)
        approved = torch.argmax(pred).item()
        self.logger.debug(f'model FNN predicts {pred}')

        return 'application approved' if approved==0 else 'application denied'

        



# p= Predict()
# p.prediction(CustomerAttributes())

# # python -m src.model_scripts.predict