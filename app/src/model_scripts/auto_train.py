'''
this function is used to autotrain the model 
'''

import torch 
from torch.utils.data import TensorDataset, DataLoader

from torch.optim import Adam 
from torch.nn import CrossEntropyLoss, MSELoss
import logging 
from typing import Any
import pickle 

from utils.constants import ConstantFilenames
from utils.schemas import ModelTrainingBasemodel
from src.model_scripts.models import FNN, SLP, KMeansFNN, AutoencoderFNN
from src.model_scripts.metrics import Metrics
from utils.plotting import Plotting


class AutoTrain: 
    ''' 
    autotrains the model from scratch 
    keep 1 instance per model since the naming depends on the modeltype selection in model training basemodel 
    '''
    def __init__(self, args: ModelTrainingBasemodel) -> None:
        self.logger= logging.getLogger('main_logger')
        self.args = args 
    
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

    def train_loop(self, model: SLP| FNN| KMeansFNN| AutoencoderFNN, 
                   optimizer: Adam,
                   loss_func: CrossEntropyLoss| MSELoss, 
                   modelmetrics: Metrics | None, 
                   train_dataloader: DataLoader, 
                   test_dataloader: DataLoader, 
                   device) -> tuple [Any, Adam, Metrics]: 

        if not modelmetrics: 
            modelmetrics= Metrics(model.args, 
                                  'cel' if isinstance(loss_func, CrossEntropyLoss) else 'mse',
                                  device)


        # the model, optimizer, loss funciton, model metrics are kept 
            # these are the most updated versions of themselves, and will contonue training from them 

        # there will be no model loaded in, it will be trained from scratch 
        epochs_without_improvement= 0 

        # do training loop 
        for epoch in range(self.args.max_epochs): # upper bound of 100 epochs  
            modelmetrics.epoch_resets() # reset losses/ metrics 

            model.train()
            for x,y in train_dataloader: 
                # place onto gpu if available 
                x,y = x.to(device), y.to(device)
                if isinstance(loss_func, CrossEntropyLoss) :  
                    y= y.flatten()


                pred = model(x)

                loss = loss_func(pred, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                modelmetrics.batch_update(loss.item()/len(train_dataloader),  pred, y, level = 'train')
                    

            model.eval()
            with torch.no_grad(): 
                for x,y in test_dataloader: 
                    # place onto gpu if needed 
                    x,y = x.to(device), y.to(device)
                    if isinstance(loss_func, CrossEntropyLoss) : 
                        y= y.flatten()

                    pred = model(x)

                    test_loss = loss_func(pred, y)

                    modelmetrics.batch_update(test_loss.item()/len(test_dataloader),  pred, y, level ='test')


            # impement early stopping based on loss 
            if abs( modelmetrics.epoch_loss - modelmetrics.min_loss) < self.args.min_delta: 
                epochs_without_improvement += 1
            modelmetrics.min_loss

            print(f'Epoch {modelmetrics.epochs} Train Loss {modelmetrics.epoch_loss} (Best Loss {modelmetrics.min_loss}) Test Loss {modelmetrics.epoch_loss_test}, {epochs_without_improvement}' )
            modelmetrics.epoch_updates()

            # the min loss is calc after update epoch level 

            if epochs_without_improvement >= self.args.patience: 
                self.logger.info('early stopping metric is met ')
                break 

        # once the training loop is done, return the model, optimizer and also the modelmetrics instance 

        return model, optimizer, modelmetrics # all instances 


    def train_slp(self) :
        '''
        this does auto training 
            it uses the model and optimizer initalized in the basemodel class 
        '''
        train_dataloader, test_dataloader =self.get_data()

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        model = SLP(input_size = self.args.input_size, 
                    output_size =self.args.output_size)
        
        
        model= model.to(device)
        # make optimizer, cannot reuse across different models, depends on different initializations 
        optimizer = Adam(model.parameters(), lr = self.args.lr, weight_decay= 1e-2)

        # # get loss function CEL or MSEL based on classification or regression 
        loss_func = CrossEntropyLoss() # stateless, so they can be sharead acorss different models 

        # initialize model metric tracker and state 
        modelmetrics = Metrics(self.args, 
                                    'cel' if isinstance(loss_func, CrossEntropyLoss) else 'mse', 
                                    device )

        # FIXME if loading in: 
            # update model state dict 
            # update optiomizer state dict 
            # update modelmetrics 

        model, optimizer, modelmetrics= self.train_loop( # trained model, optimzer, updated modelmetrics 
                model = model, 
                optimizer = optimizer, 
                loss_func= loss_func, 
                modelmetrics=modelmetrics,
                train_dataloader=train_dataloader, 
                test_dataloader= test_dataloader, 
                device= device
            )


        # create the model state along with the model and optimizer state dict 
        model_state= modelmetrics.generate_model_state(model_state_dict = model.state_dict(), 
                                                        optimizer_state_dict= optimizer.state_dict())
        self.logger.info('model state creates/updated with training information') 

        print(model_state.keys())
        torch.save(model_state, self.args.model_filename)
        self.logger.debug(f'model training complete and saved to {self.args.model_filename}')

        Plotting().nn_plotting(self.args, model_state)
        return 


    def train_fnn(self) :
        '''
        this does auto training 
            it uses the model and optimizer initalized in the basemodel class 
        '''
        train_dataloader, test_dataloader =self.get_data()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = FNN(input_size = self.args.input_size, 
                    hidden_sizes =self.args.hidden_sizes,
                    output_size =self.args.output_size)
        
        model= model.to(device)
        # make optimizer, cannot reuse across different models, depends on different initializations 
        optimizer = Adam(model.parameters(), lr = self.args.lr, weight_decay= 1e-2)

        # # get loss function CEL or MSEL based on classification or regression 
        loss_func = CrossEntropyLoss() # stateless, so they can be sharead acorss different models 

        # initialize model metric tracker and state 
        modelmetrics = Metrics(self.args, 
                                    'cel' if isinstance(loss_func, CrossEntropyLoss) else 'mse', 
                                    device )

        model, optimizer, modelmetrics= self.train_loop( # trained model, optimzer, updated modelmetrics 
                model = model, 
                optimizer = optimizer, 
                loss_func= loss_func, 
                modelmetrics=modelmetrics,
                train_dataloader=train_dataloader, 
                test_dataloader= test_dataloader, 
                device= device
            )


        # create the model state along with the model and optimizer state dict 
        model_state= modelmetrics.generate_model_state(model_state_dict = model.state_dict(), 
                                                        optimizer_state_dict= optimizer.state_dict())
        self.logger.info('model state creates/updated with training information') 

        print(model_state.keys())
        torch.save(model_state, self.args.model_filename)
        self.logger.debug(f'model training complete and saved to {self.args.model_filename}')

        Plotting().nn_plotting(self.args, model_state)
        return 

    def train_kmeans_fnn(self) :
        '''
        this does auto training 
            it uses the model and optimizer initalized in the basemodel class 
        '''
        train_dataloader, test_dataloader =self.get_data()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = KMeansFNN(k_value=self.args.k_value, 
                        adjusted_input_size = self.args.input_size + 1, # +1 for the labels that will be generated and concatednated to data  
                        hidden_sizes =self.args.hidden_sizes,
                        output_size =self.args.output_size)
        
        model= model.to(device)
        # make optimizer, cannot reuse across different models, depends on different initializations 
        optimizer = Adam(model.parameters(), lr = self.args.lr, weight_decay= 1e-2)
        # # get loss function CEL or MSEL based on classification or regression 
        loss_func = CrossEntropyLoss() # stateless, so they can be sharead acorss different models 

        # initialize model metric tracker and state 
        modelmetrics = Metrics(self.args, 
                                    'cel' if isinstance(loss_func, CrossEntropyLoss) else 'mse', 
                                    device )


        ### first, train the kmeans model 
        # get the 
        model.train_kmeans(torch.cat([xdata for xdata, _ in train_dataloader], dim = 0 ))

        ### continue onto training 
            # the data will be passed to kmeans for predict, and then the label will be concatenated before fnn predicts 
        model, optimizer, modelmetrics= self.train_loop( # trained model, optimzer, updated modelmetrics 
                model = model, 
                optimizer = optimizer, 
                loss_func= loss_func, 
                modelmetrics=modelmetrics,
                train_dataloader=train_dataloader, 
                test_dataloader= test_dataloader, 
                device= device
            )


        # create the model state along with the model and optimizer state dict 
        model_state= modelmetrics.generate_model_state(kmeans_model= model.kmeans, # this requires weights= False when loading back in 
                                                        model_state_dict = model.state_dict(), 
                                                        optimizer_state_dict= optimizer.state_dict())
        self.logger.info('model state creates/updated with training information') 

        print(model_state.keys())
        torch.save(model_state, self.args.model_filename)
        self.logger.debug(f'model training complete and saved to {self.args.model_filename}')

        Plotting().nn_plotting(self.args, model_state)
        return 

    def train_autoencoder_fnn(self) :
        '''
        this does auto training 
            it uses the model and optimizer initalized in the basemodel class 
        '''
        train_dataloader, test_dataloader =self.get_data()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = AutoencoderFNN(input_size = self.args.input_size, 
                        hidden_sizes =self.args.hidden_sizes,
                        output_size =self.args.output_size, 
                        embedding_size = self.args.autoencoder_embedding_size)
        
        model= model.to(device)

        #----- 
        # pretrain the autoencoder 
            # the model.state dict is saved for both the autoencoder and fnn models 
            # the optimizer.state dict is saved for each of the autoencdoer and fnn: 
                # fnn_optimizer.staet dict and autoencoder_optimizer.statedict 
        autoencoder_optimizer = Adam(model.autoencoder.parameters(), lr = self.args.lr, weight_decay = 1e-2)
        autoencoder_loss_func= MSELoss() # stateless, can share if needed 

        # set autoencoder to train only # FIXME early stopping 
        model.autoencoder.train()
        for epoch in range(20): 
            epoch_loss = 0 
            for x,y in train_dataloader: 
                x= x.to(device)
                y= y.to(device)

                # for anomaly detection, train on only majority class/ non default class 
                # x_clean= x[y.flatten() ==0]
                # if len(x_clean)==0: continue 
                # otherwise, it is unzupervised feature compression

                reconstructed_compression = model.autoencoder(x)
                loss = autoencoder_loss_func(reconstructed_compression, x)

                autoencoder_optimizer.zero_grad()
                loss.backward()
                autoencoder_optimizer.step()

                epoch_loss += loss.item()

            print(f'Autoencoder Epoch {epoch}, Loss {epoch_loss}')

        # the autoecoder is now trained on encoding and decoding step 
        # now freezethe autoencoder leayers 
        for param in model.autoencoder.parameters(): 
            param.requires_grad = False 
        #------ 
        # now model has forward with autoencoder's encoding layer

        # make optimizer, cannot reuse across different models, depends on different initializations 
        fnn_optimizer = Adam(model.parameters(), lr = self.args.lr, weight_decay=0 )# NO weight decay

        
        # # get loss function CEL or MSEL based on classification or regression 
        fnn_loss_func = CrossEntropyLoss() # stateless, so they can be sharead acorss different models 

        # initialize model metric tracker and state 
        modelmetrics = Metrics(self.args, 
                                    'cel' if isinstance(fnn_loss_func, CrossEntropyLoss) else 'mse', 
                                    device )


        ### continue onto training 
            # the data will be passed to kmeans for predict, and then the label will be concatenated before fnn predicts 
        model, optimizer, modelmetrics= self.train_loop( # trained model, optimzer, updated modelmetrics 
                model = model, 
                optimizer = fnn_optimizer, 
                loss_func= fnn_loss_func, 
                modelmetrics=modelmetrics,
                train_dataloader=train_dataloader, 
                test_dataloader= test_dataloader, 
                device= device
            )


        # create the model state along with the model and optimizer state dict for both autoencoder and fnn 
        model_state= modelmetrics.generate_model_state( # autoencoder_model_state_dict = model.autoencoder.state_dict(), - included in model state dict 
                                                        autoencoder_optimizer_state_dict = autoencoder_optimizer.state_dict(),  
                                                       model_state_dict = model.state_dict(), 
                                                        optimizer_state_dict= optimizer.state_dict())
        self.logger.info('model state creates/updated with training information') 

        print(model_state.keys())
        torch.save(model_state, self.args.model_filename)
        self.logger.debug(f'model training complete and saved to {self.args.model_filename}')

        Plotting().nn_plotting(self.args, model_state)
        return 


    # # def train_autoencoder(self, model)
    # def train_slp_old(self) :
    #         '''
    #         this does auto training 
    #             it uses the model and optimizer initalized in the basemodel class 
    #         '''
    #         train_dataloader, test_dataloader =self.get_data()
    
    #         device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    #         model = SLP(input_size = self.args.input_size, 
    #                     output_size =self.args.output_size)
          
            
    #         model= model.to(device)
    #         # make optimizer, cannot reuse across different models, depends on different initializations 
    #         optimizer = Adam(model.parameters(), lr = self.args.lr, weight_decay= 1e-2)
    
    #         # # get loss function CEL or MSEL based on classification or regression 
    #         loss_func = CrossEntropyLoss() # stateless, so they can be sharead acorss different models 
    
    #         # initialize model metric tracker and state 
    #         modelmetrics = Metrics(self.args, 
    #                                     'cel' if isinstance(loss_func, CrossEntropyLoss) else 'mse', 
    #                                     device )
    
    #         model_state_class = ModelState(self.args)
    
    #         # there will be no model loaded in, it will be trained from scratch 
    #         epochs_without_improvement= 0 
    
    #         # do training loop 
    #         for epoch in range(100): # upper bound of 100 epochs  
    #             modelmetrics.epoch_resets() # reset losses/ metrics 
    
    #             model.train()
    #             for x,y in train_dataloader: 
    #                 # place onto gpu if available 
    #                 x,y = x.to(device), y.to(device)
    #                 if isinstance(loss_func, CrossEntropyLoss) :  
    #                     y= y.flatten()
    
    
    #                 pred = model(x)
    
    #                 loss = loss_func(pred, y)
    
    #                 optimizer.zero_grad()
    #                 loss.backward()
    #                 optimizer.step()
    
    #                 modelmetrics.batch_update(loss.item()/len(train_dataloader),  pred, y, level = 'train')
                     
    
    #             model.eval()
    #             with torch.no_grad(): 
    #                 for x,y in test_dataloader: 
    #                     # place onto gpu if needed 
    #                     x,y = x.to(device), y.to(device)
    #                     if isinstance(loss_func, CrossEntropyLoss) : 
    #                         y= y.flatten()
    
    #                     pred = model(x)
    
    #                     test_loss = loss_func(pred, y)
    
    #                     modelmetrics.batch_update(test_loss.item()/len(test_dataloader),  pred, y, level ='test')
    
    
    #             # impement early stopping based on loss 
    #             if abs( modelmetrics.epoch_loss - modelmetrics.min_loss) < self.args.min_delta: 
    #                 epochs_without_improvement += 1
    #             modelmetrics.min_loss
    
    #             print(f'Epoch {model_state_class.epochs+ epoch} Train Loss {modelmetrics.epoch_loss} (Best Loss {modelmetrics.min_loss}) Test Loss {modelmetrics.epoch_loss_test}, {epochs_without_improvement}' )
    #             modelmetrics.epoch_updates()
    
    #             '''
    #             the min loss is calc after update epoch level 
    
    #             self.epoch loss is normal 
    #             '''
    
    #             if epochs_without_improvement >= self.args.patience: 
    #                 self.logger.info('early stopping metric is met ')
    #                 break 
    

    #         # create the model state along with the model and optimizer state dict 
    #         model_state= modelmetrics.generate_model_state(model_state_dict = model.state_dict(), 
    #                                                        optimizer_state_dict= optimizer.state_dict())
    #         self.logger.info('model state creates/updated with training information') 

    #         print(model_state.keys())
    #         torch.save(model_state, self.args.model_filename)
    #         self.logger.debug(f'model training complete and saved to {self.args.model_filename}')
    
    #         Plotting().nn_plotting(self.args, model_state)
    #         return 
    

    # # # do model training 
    # # def train_fnn(self) :
    # #     '''
    # #     this does auto training 
    # #         it uses the model and optimizer initalized in the basemodel class 
    # #     '''
    # #     train_dataloader, test_dataloader =self.get_data()

    # #     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # #     model = FNN(input_size = self.args.input_size, 
    # #                 hidden_sizes= self.args.hidden_sizes,
    # #                 output_size =self.args.output_size)
      
        
    # #     model= model.to(device)
    # #     # make optimizer, cannot reuse across different models, depends on different initializations 
    # #     optimizer = Adam(model.parameters(), lr = self.args.lr, weight_decay= 1e-2)

    # #     # # get loss function CEL or MSEL based on classification or regression 
    # #     loss_func = CrossEntropyLoss() # stateless, so they can be sharead acorss different models 

    # #     # initialize model metric tracker and state 
    # #     modelmetrics = ModelMetrics(self.args, 'cel' if isinstance(loss_func, CrossEntropyLoss) else 'mse')
    # #     modelmetrics.initialize_metrics(device)

    # #     model_state_class = ModelState(self.args)

    # #     # there will be no model loaded in, it will be trained from scratch 
    # #     epochs_without_improvement= 0 

    # #     # do training loop 
    # #     for epoch in range(100): # upper bound of 100 epochs  
    # #         modelmetrics.reset_metric_trackers() # reset losses/ metrics 

    # #         model.train()
    # #         for x,y in train_dataloader: 
    # #             # place onto gpu if available 
    # #             x,y = x.to(device), y.to(device)
    # #             if isinstance(loss_func, CrossEntropyLoss) :  
    # #                 y= y.flatten()


    # #             pred = model(x)

    # #             loss = loss_func(pred, y)

    # #             optimizer.zero_grad()
    # #             loss.backward()
    # #             optimizer.step()

    # #             modelmetrics.update_batch_level(loss.item()/len(train_dataloader),  pred, y, level = 'train')
                 

    # #         model.eval()
    # #         with torch.no_grad(): 
    # #             for x,y in test_dataloader: 
    # #                 # place onto gpu if needed 
    # #                 x,y = x.to(device), y.to(device)
    # #                 if isinstance(loss_func, CrossEntropyLoss) : 
    # #                     y= y.flatten()

    # #                 pred = model(x)

    # #                 test_loss = loss_func(pred, y)

    # #                 modelmetrics.update_batch_level(test_loss.item()/len(test_dataloader),  pred, y, level ='test')


    # #         # impement early stopping based on loss 
    # #         if abs( modelmetrics.epoch_loss - modelmetrics.min_loss) < self.args.min_delta: 
    # #             epochs_without_improvement += 1
    # #         modelmetrics.min_loss

    # #         print(f'Epoch {model_state_class.epochs+ epoch} Train Loss {modelmetrics.epoch_loss} (Best Loss {modelmetrics.min_loss}) Test Loss {modelmetrics.epoch_loss_test}, {epochs_without_improvement}' )
    # #         modelmetrics.update_epoch_level()

    # #         '''
    # #         the min loss is calc after update epoch level 

    # #         self.epoch loss is normal 
    # #         '''

    # #         if epochs_without_improvement >= self.args.patience: 
    # #             self.logger.info('early stopping metric is met ')
    # #             break 

    # #     model_state = model_state_class.preserve_model_state(model, optimizer, modelmetrics)
    # #     self.logger.info('model state creates/updated with training information') 


    # #     torch.save(model_state, self.args.model_filename)
    # #     self.logger.debug(f'model training complete and saved to {self.args.model_filename}')

    # #     Plotting().nn_plotting(self.args, model_state)
    # #     return 

    # # def train_kmeans_fnn(self) :
    # #     '''
    # #     this does auto training 
    # #         it uses the model and optimizer initalized in the basemodel class 
    # #     '''
    # #     train_dataloader, test_dataloader =self.get_data()

    # #     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # #     model = KMeansFNN(k_value=self.args.k_value, 
    # #                       adjusted_input_size = self.args.input_size + 1, # +1 for the cluster labels  
    # #                     hidden_sizes= self.args.hidden_sizes,
    # #                     output_size =self.args.output_size)
      
        
    # #     model= model.to(device)
    # #     # make optimizer, cannot reuse across different models, depends on different initializations 
    # #     optimizer = Adam(model.parameters(), lr = self.args.lr, weight_decay= 1e-2)

    # #     # # get loss function CEL or MSEL based on classification or regression 
    # #     loss_func = CrossEntropyLoss() # stateless, so they can be sharead acorss different models 

    # #     # initialize model metric tracker and state 
    # #     modelmetrics = ModelMetrics(self.args, 'cel' if isinstance(loss_func, CrossEntropyLoss) else 'mse')
    # #     modelmetrics.initialize_metrics(device)

    # #     model_state_class = ModelState(self.args)

    # #     # there will be no model loaded in, it will be trained from scratch 
    # #     epochs_without_improvement= 0 

    # #     # do training loop 
    # #     for epoch in range(100): # upper bound of 100 epochs  
    # #         modelmetrics.reset_metric_trackers() # reset losses/ metrics 

    # #         model.train()
    # #         for x,y in train_dataloader: 
    # #             # place onto gpu if available 
    # #             x,y = x.to(device), y.to(device)
    # #             if isinstance(loss_func, CrossEntropyLoss) :  
    # #                 y= y.flatten()


    # #             pred = model(x)

    # #             loss = loss_func(pred, y)

    # #             optimizer.zero_grad()
    # #             loss.backward()
    # #             optimizer.step()

    # #             modelmetrics.update_batch_level(loss.item()/len(train_dataloader),  pred, y, level = 'train')
                 

    # #         model.eval()
    # #         with torch.no_grad(): 
    # #             for x,y in test_dataloader: 
    # #                 # place onto gpu if needed 
    # #                 x,y = x.to(device), y.to(device)
    # #                 if isinstance(loss_func, CrossEntropyLoss) : 
    # #                     y= y.flatten()

    # #                 pred = model(x)

    # #                 test_loss = loss_func(pred, y)

    # #                 modelmetrics.update_batch_level(test_loss.item()/len(test_dataloader),  pred, y, level ='test')


    # #         # impement early stopping based on loss 
    # #         if abs( modelmetrics.epoch_loss - modelmetrics.min_loss) < self.args.min_delta: 
    # #             epochs_without_improvement += 1
    # #         modelmetrics.min_loss

    # #         print(f'Epoch {model_state_class.epochs+ epoch} Train Loss {modelmetrics.epoch_loss} (Best Loss {modelmetrics.min_loss}) Test Loss {modelmetrics.epoch_loss_test}, {epochs_without_improvement}' )
    # #         modelmetrics.update_epoch_level()

    # #         '''
    # #         the min loss is calc after update epoch level 

    # #         self.epoch loss is normal 
    # #         '''

    # #         if epochs_without_improvement >= self.args.patience: 
    # #             self.logger.info('early stopping metric is met ')
    # #             break 

    # #     model_state = model_state_class.preserve_model_state(model, optimizer, modelmetrics)
    # #     self.logger.info('model state creates/updated with training information') 


    # #     torch.save(model_state, self.args.model_filename)
    # #     self.logger.debug(f'model training complete and saved to {self.args.model_filename}')

    # #     Plotting().nn_plotting(self.args, model_state)
    # #     return 

    # def train_autoencoder_fnn(self) :
    #     '''
    #     this does auto training 
    #         it uses the model and optimizer initalized in the basemodel class 
    #     '''
    #     train_dataloader, test_dataloader =self.get_data()

    #     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #     model = AutoencoderFNN(input_size = self.args.input_size, 
    #                 hidden_sizes= self.args.hidden_sizes,
    #                 output_size =self.args.output_size)
        
        
    #     model= model.to(device)
       
    #     #----- 
    #     # pretrain the autoencoder 
    #         # the model.state dict is saved for both the autoencoder and fnn models 
    #         # the optimizer.state dict is saved for each of the autoencdoer and fnn: 
    #             # fnn_optimizer.staet dict and autoencoder_optimizer.statedict 
    #     autoencoder_optimizer = Adam(model.autoencoder.parameters(), lr = self.args.lr, weight_decay = 1e-2)
    #     autoencoder_loss_func= MSELoss() # stateless, can share if needed 

    #     # set autoencoder to train only
    #     model.autoencoder.train()
    #     for epoch in range(20): 
    #         epoch_loss = 0 
    #         for x,y in train_dataloader: 
    #             x= x.to(device)
    #             y= y.to(device)

    #             # for anomaly detection, train on only majority class/ non default class 
    #             # x_clean= x[y.flatten() ==0]
    #             # if len(x_clean)==0: continue 
    #             # otherwise, it is unzupervised feature compression

    #             reconstructed_compression = model.autoencoder(x)
    #             loss = autoencoder_loss_func(reconstructed_compression, x)

    #             autoencoder_optimizer.zero_grad()
    #             loss.backward()
    #             autoencoder_optimizer.step()

    #             epoch_loss += loss.item

    #         print(f'Autoencoder Epoch {epoch}, Loss {epoch_loss}')

    #     # the autoecoder is now trained on encoding and decoding step 
    #     # now freezethe autoencoder leayers 
    #     for param in model.autoencoder.parameters(): 
    #         param.requires_grad = False 
    #     #------ 
    #     # now model has forward with autoencoder's encoding layer

    #     # make optimizer, cannot reuse across different models, depends on different initializations 
    #     fnn_optimizer = Adam(model.parameters(), lr = self.args.lr, weight_decay= 1e-2)

        
    #     # # get loss function CEL or MSEL based on classification or regression 
    #     fnn_loss_func = CrossEntropyLoss() # stateless, so they can be sharead acorss different models 

    #     # initialize model metric tracker and state 
    #     modelmetrics = ModelMetrics(self.args, 'cel' if isinstance(fnn_loss_func, CrossEntropyLoss) else 'mse')
    #     modelmetrics.initialize_metrics(device)

    #     model_state_class = ModelState(self.args)

    #     # there will be no model loaded in, it will be trained from scratch 
    #     epochs_without_improvement= 0 

    #     # do training loop 
    #     for epoch in range(100): # upper bound of 100 epochs  
    #         modelmetrics.reset_metric_trackers() # reset losses/ metrics 

    #         model.train()
    #         for x,y in train_dataloader: 
    #             # place onto gpu if available 
    #             x,y = x.to(device), y.to(device)
    #             if isinstance(fnn_loss_func, CrossEntropyLoss) :  
    #                 y= y.flatten()


    #             pred = model(x)

    #             loss = fnn_loss_func(pred, y)

    #             fnn_optimizer.zero_grad()
    #             loss.backward()
    #             fnn_optimizer.step()

    #             modelmetrics.update_batch_level(loss.item()/len(train_dataloader),  pred, y, level = 'train')
                    

    #         model.eval()
    #         with torch.no_grad(): 
    #             for x,y in test_dataloader: 
    #                 # place onto gpu if needed 
    #                 x,y = x.to(device), y.to(device)
    #                 if isinstance(fnn_loss_func, CrossEntropyLoss) : 
    #                     y= y.flatten()

    #                 pred = model(x)

    #                 test_loss = fnn_loss_func(pred, y)

    #                 modelmetrics.update_batch_level(test_loss.item()/len(test_dataloader),  pred, y, level ='test')


    #         # impement early stopping based on loss 
    #         if abs( modelmetrics.epoch_loss - modelmetrics.min_loss) < self.args.min_delta: 
    #             epochs_without_improvement += 1
    #         modelmetrics.min_loss

    #         print(f'Epoch {model_state_class.epochs+ epoch} Train Loss {modelmetrics.epoch_loss} (Best Loss {modelmetrics.min_loss}) Test Loss {modelmetrics.epoch_loss_test}, {epochs_without_improvement}' )
    #         modelmetrics.update_epoch_level()

    #         '''
    #         the min loss is calc after update epoch level 

    #         self.epoch loss is normal 
    #         '''

    #         if epochs_without_improvement >= self.args.patience: 
    #             self.logger.info('early stopping metric is met ')
    #             break 


    #     #### HOW TO SAVE???? # FIXME do beeter saving way 

    #     model_state = model_state_class.preserve_model_state(model, optimizer, modelmetrics)
    #     self.logger.info('model state creates/updated with training information') 


    #     torch.save(model_state, self.args.model_filename)
    #     self.logger.debug(f'model training complete and saved to {self.args.model_filename}')

    #     Plotting().nn_plotting(self.args, model_state)
    #     return 

