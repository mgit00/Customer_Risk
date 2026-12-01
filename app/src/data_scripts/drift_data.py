

'''
this files makes the data drift
'''

import logging

from utils.schemas import DriftDataBasemodel
from src.data_scripts.data_processing import DataProcessing

import pandas as pd 
import numpy as np 
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
import cloudpickle 

class DriftData(DataProcessing): 
    def __init__(self) -> None:
        self.logger = logging.getLogger('main_logger')


    def drift_driver(self, drift_settings: DriftDataBasemodel ) -> None: 
        '''
        this drifts the data and saves it to dataset/processed/... 
        rewrites: xtrain, xtest, ytrain, ytest
        # TODO have to redo pipeline??? 
        '''
        # NOTE can figure out how to inverse transform to add to original data, then re call process data 
            # one hot binary vars to include them in as it was before  

        
        # load in pipeline and data 
        xtrain= pd.read_csv('dataset/processed/xtrain.csv')
        xtest= pd.read_csv('dataset/processed/xtest.csv')
        ytrain= pd.read_csv('dataset/processed/ytrain.csv')
        ytest= pd.read_csv('dataset/processed/ytest.csv')

        # join the data back together 
        train = pd.concat([xtrain, ytrain], axis = 1 )
        test = pd.concat([xtest, ytest], axis = 1)

        # full = pd.concat([train, test], axis = 0 )

        # # put full data through pipeline
        # with open('dataset/processed/x_pipeline.pkl', 'rb') as filename: 
        #     pipeline = cloudpickle.load(filename)

        # transformed = pipeline.transform(full )
        transformed =pd.concat([train, test], axis = 0 )

        # get synthetic data 
        components= drift_settings._gaussian_mixture_components 
        count = transformed.shape[0] // drift_settings.sample_percentage # int(round(multiplcaition)) also works 
        self.logger.debug(f'generating synthetic data of {count} rows')
        
        gaussian_mixture= GaussianMixture(n_components=components, random_state=1).fit(transformed) 
        synthetic, other = gaussian_mixture.sample(n_samples = count ) # synthetic data 
        synthetic = pd.DataFrame(data= synthetic, columns= transformed.columns)

        # shift synthetic data 
            # shift the synthetic data by standard dev
            # shift by original std if wanting to keep original data baseline 
            # for now, shift by already drifted data to keep changing data rapidly
        shift = drift_settings.shift_multiplicative
        self.logger.debug(f'synthetic shifted by {shift} of standard deviation')

        synthetic = synthetic + (shift * transformed.std())

        # add synthetic data back to dataset, and save as normal 
            # after processing on y data 
        augmented = pd.concat([transformed, synthetic], axis = 0 )

        x= augmented.drop(labels = ['LoanApproved'], axis = 1, inplace = False)
        y= self.y_processing(augmented[['LoanApproved']])

            # split the data 
        xtrain, xtest, ytrain, ytest= train_test_split(x, y, test_size=.3, 
            random_state= 1, shuffle = True, 
            stratify= y) # classification, keep frequencies the same

            # no need to do transformations, already done 
            # save data 
        self.logger.info(f'dataset grew from {transformed.shape[0]} to {augmented.shape[0]}')


        # save in directory and update data in zip 
        self.saving_data(None, None, xtrain, xtest, ytrain, ytest)
        self.zip_data()


    def y_processing(self, y: pd.DataFrame)-> pd.DataFrame: 
        '''
        maps target feature y back to binary classification after synthetic transform 
            synthetic tranform can cause non-int values  
        '''
        y.loc[:, 'LoanApproved'] = np.where(y['LoanApproved'] < .5 , 0, 1  )
        return y 