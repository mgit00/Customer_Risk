'''
this file contains constant information
''' 

from enum import Enum 

class ModelType(str, Enum): 
    '''
    gets name and value for various models to be implemented 
    there are 4 models to be trained 
    '''
    slp  = 'slp_model'
    fnn = 'fnn_model'
    kmeans_fnn = 'kmeans_fnn_model'
    autoencoder_kmeans_fnn = 'autoencoder_kmeans_fnn_model'

class ModelSettings(int, Enum): 
    '''
    model settings across application
    '''
    input_size = 53
    output_size = 2 

class Levels(Enum): 
    '''
    used to choose argument choices
    '''
    TRAIN= 'train'
    TEST= 'test'
class LossFunc(Enum): 
    MSE= 'mse'
    CrossEntropyLoss= 'cel'


class ConstantFilenames(str, Enum): # changed from basemodel, keep these values static  
    '''
    class to deal with data processing pipeline filenames 
        there is no a specific configuration for the pipeline, so it is ok to use constant filenames  
    
    read in: 
        dataset/  

    save to: 
        saved_data/ 
            data_processing/ 
            clusters/ 
            trained_models/ 
                slp/ 
                fnn/ 
                ... 
    '''
    ### data processing 
    # # customer credit application file - raw data 
    # application_record = 'dataset/application_record.csv'
    # # customer history - raw data 
    # credit_record = 'dataset/credit_record.csv' 
    loan_record= 'dataset/Loan.csv' # raw data 


    ### processed data 
    # saved processed data file, used for model training 
    data_filename = 'dataset/processed/torch_data.pt'
    # augmented data file, used to check if data has drifted 
    augmented_data_filename= 'dataset/processed/augmented_torch_data.pt'
    # data statistics file
    data_statistics = 'dataset/processed_statistics/torch_data.json'
    augmented_data_statistics = 'dataset/processed_statistics/augmented_torch_data.json'


    ### for clustering model saving: 
    elbow_curve_for_kmeans = 'data_saved/clusters/elbow_curve_for_kmeans.png' # plot 


    ### saved trained models 
        # just 1 file at a time, just needed to make the parent folders
        # cant do _name_, ValueError: _names_ are reserved for future Enum use 
    _slp= f'data_saved/trained_models/{ModelType.slp.name}/temp.pt'
    _fnn= f'data_saved/trained_models/{ModelType.fnn.name}/temp.pt'
    _kmeans_fnn= f'data_saved/trained_models/{ModelType.kmeans_fnn.name}/temp.pt'
    _autoencoder_kmeans_fnn= f'data_saved/trained_models/{ModelType.autoencoder_kmeans_fnn.name}/temp.pt'


