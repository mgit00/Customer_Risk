
# from utils.utils import Utils 
# from src.model_scripts.models import  SLP, FNN, KMeansFNN, AutoencoderKmeansFNN
# from src.model_scripts.train import Train 
# from utils.plotting import Plotting
# from utils.schemas import ModelTrainingBasemodel
# from utils.constants import ConstantFilenames, ModelSettings, ModelType

# import torch
# from sklearn.model_selection import train_test_split
# from torch.utils.data import TensorDataset , DataLoader
# import logging 
# import numpy as np 


# class ModelHelper:
#     '''
#     this class is used to help train the model 

#     this includes: 
#         loading in data 
#         creating dataloader objects after wrapping to tensor datasets 
#         calling training loop 
#     '''


#     def __init__(self, model_training_args_basemodel: ModelTrainingBasemodel) -> None:
#         self.model_training_args = model_training_args_basemodel

#         self.logger= logging.getLogger('main_logger')
#         # output mode is classification 


#     def prepare_data(self) -> tuple[DataLoader,  DataLoader]: 
#         '''
#         this prepares data to be passed to the models
#         loads in data 
#         makes dataloader objects 
#         '''
#         # loading in current, non augmented data 
#         torch_data= torch.load(ConstantFilenames.data_filename, weights_only=True) # processed data already split 

#         # wrap the data into tensor datasets 
#         train= TensorDataset(torch_data['trainx'], torch_data['trainy'])
#         test = TensorDataset(torch_data['testx'], torch_data['testy'])

#         # conver to dataloader to shuffle and easily iterate through data 
#         train_loader= DataLoader(train, batch_size=self.model_training_args.batch_size, shuffle = True)
#         test_loader = DataLoader(test, batch_size =self.model_training_args.batch_size, shuffle = True)

#         self.logger.info('tensordataset is batched and shuffled with dataloader')

#         return train_loader, test_loader


#     def prepare_model_definition(self, train: DataLoader, test: DataLoader): 
#         '''
#         this preps all needed info for the auto training loop
#         - model choosing 
#         '''

#         input_size = ModelSettings.input_size
#         hidden_sizes = self.model_training_args.hidden_sizes
#         output_size = ModelSettings.output_size

#         model_type= self.model_training_args.model_type
#         if model_type == ModelType.slp: 
#             pass # FIXME continue on 
