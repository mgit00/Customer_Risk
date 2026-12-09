'''
this function is used to autotrain the model 
'''

import torch 
from torch.utils.data import TensorDataset, DataLoader

from torch.optim import Adam 
from torch.nn import CrossEntropyLoss
import logging 

from utils.constants import ConstantFilenames, ModelType, ModelSettings, LossFunc, Levels
from utils.schemas import ModelTrainingBasemodel
from pipeline.models import FNN
from src.model_scripts.trackers.model_metrics import ModelMetrics
from src.model_scripts.trackers.model_state import ModelState 
from utils.plotting import Plotting


class AutoTrain: 
    ''' autotrains the model from scratch '''
    def __init__(self) -> None:
        self.logger= logging.getLogger('main_logger')
        self.args = ModelTrainingBasemodel(model_type= ModelType.fnn, load_model = False )

        self.epochs_without_improvement = 0 
        self.patience= 5 
        self.min_delta = .005
        self.best_loss = float('inf')
        
        pass


    # load in current data (augmented or not, doesnt matter)
    def get_data(self) -> tuple : # tuple of dataloaders  
        # load in data
        torch_data= torch.load(ConstantFilenames.data_filename, weights_only=True) # processed data already split 

        data = {'trainx':torch_data['xtrain'], 'testx':torch_data['xtest'], 
                'trainy':torch_data['ytrain'], 'testy':torch_data['ytest']}


        # zip into tensordataset: train and test (for train loop parts)
        train = TensorDataset(data['trainx'], data['trainy'])
        test = TensorDataset(data['testx'], data['testy'])

        # make dataloader objects 
        # use dataloader to iterate through tensordatasets 
        train_loader = DataLoader(train, batch_size = self.args.batch_size, shuffle = True)
        test_loader = DataLoader(test, batch_size  = self.args.batch_size, shuffle = True )
            # shuffle batches, smaller batch size = less memory requirement, but more noisy updates within epoch 
            # epoch goes over entire dataset 

        return  train_loader, test_loader 


    # do model training 
    def train(self ) :
        train_dataloader, test_dataloader =self.get_data()

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


        model = FNN(input_size = ModelSettings.input_size, 
                    hidden_sizes= self.args.hidden_sizes,
                    output_size =ModelSettings.output_size)
        model= model.to(device)
        # make optimizer 
        optimizer = Adam(model.parameters(), lr = self.args.lr, weight_decay= 1e-2)

        # # get loss function CEL or MSEL based on classification or regression 
        loss_func = CrossEntropyLoss()
        mode = LossFunc.CrossEntropyLoss

        # initialize model metric tracker and state 
        modelmetrics = ModelMetrics(mode)
        modelmetrics.initialize_metrics(device)

        model_state_class = ModelState(self.args)

        # there will be no model loaded in, it will be trained from scratch 

        # do training loop 
        for epoch in range(100): # upper bound of 100 epochs  
            modelmetrics.reset_metric_trackers() # reset losses/ metrics 

            model.train()
            for x,y in train_dataloader: 
                # place onto gpu if available 
                x,y = x.to(device), y.to(device)
                if mode == LossFunc.CrossEntropyLoss: 
                    y= y.flatten()


                pred = model(x)

                loss = loss_func(pred, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                modelmetrics.update_batch_level(loss.item()/len(train_dataloader),  pred, y, level = Levels.TRAIN)
                 

            model.eval()
            with torch.no_grad(): 
                for x,y in test_dataloader: 
                    # place onto gpu if needed 
                    x,y = x.to(device), y.to(device)
                    if mode == LossFunc.CrossEntropyLoss: 
                        y= y.flatten()

                    pred = model(x)

                    test_loss = loss_func(pred, y)

                    modelmetrics.update_batch_level(test_loss.item()/len(test_dataloader),  pred, y, level = Levels.TEST)


            # impement early stopping based on loss 
            if abs( modelmetrics.epoch_loss - modelmetrics.min_loss) < self.min_delta: 
                self.epochs_without_improvement += 1
            modelmetrics.min_loss

            print(f'Epoch {model_state_class.epochs+ epoch} Train Loss {modelmetrics.epoch_loss} (Best Loss {modelmetrics.min_loss}) Test Loss {modelmetrics.epoch_loss_test}, {self.epochs_without_improvement}' )
            modelmetrics.update_epoch_level()

            '''
            the min loss is calc after update epoch level 

            self.epoch loss is normal 
            '''

            if self.epochs_without_improvement >= self.patience: 
                self.logger.info('early stopping metric is met ')
                break 

        model_state = model_state_class.preserve_model_state(model, optimizer, modelmetrics)
        self.logger.info('model state creates/updated with training information') 


        torch.save(model_state, self.args.model_filename)
        self.logger.debug(f'model training complete and saved to {self.args.model_filename}')

        Plotting().nn_plotting(self.args, model_state)
        return 
