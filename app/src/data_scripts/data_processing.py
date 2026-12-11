


'''
data.zip 
  application_record.csv (constant)
  credit_record.csv (constant)

  data processing: ( later on: join application record and credit record, left join on id )
    split data as train, test 
    split as trainx,trainy, testx,testy 

    do pipeline on train x 
      application_record_pipeline.pkl (saved)

    transform: 
      trainx_processed.csv (saved)
      testx_processed.csv (saved)
    process: 
      trainy_processed.csv (saved)
      testy_processed.csv (saved)


note: when data drift is to be done, it will be done on the target variable 
the credit_record.csv will be updated with new values which can increase the risk score of an ID (month doesnt matter here)
'''


import logging 
from pathlib import Path 
import zipfile
import cloudpickle

from utils.constants import ConstantFilenames

import pandas as pd 
import numpy as np 
import torch
import json 

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer 
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import SplineTransformer, OrdinalEncoder , KBinsDiscretizer, OneHotEncoder, StandardScaler, RobustScaler, MinMaxScaler, PowerTransformer, QuantileTransformer
from sklearn.base import BaseEstimator


class DataProcessing: 
    '''
    this class sets up dataset folder from the application and credit records 

    data.zip has application_record.csv, credit_record.csv 

    load in data and make x, y data 
        will be trainx, testx, trainy, testx data 
    
    create pipeline for trainx 
    save the processed data 
    '''
    def __init__(self) -> None:
        self.logger = logging.getLogger('main_logger')

    def driver(self) -> None : 
        '''
        unzip data 
        load and split data
        do train test split 
            do pipeline on trainx 
            process trainx, testx, trainy, testy 
        '''

        self.unzip_data()

        # do work 
        self.processing()

        self.zip_data()

        return 



    def unzip_data(self) -> None : 
        ''' 
        unzips data.zip if needed 
        working dir = app 
        '''
        original_data = 'app/dataset/Loan.csv'
        path = Path(original_data)

        if path.is_file(): 
            self.logger.debug ('data.zip is unzipped already')

        else: 
            # unzip the data 
            zip_path = 'data.zip'
            extracted_to_path= './dataset/' # current directory 

            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(extracted_to_path)
            self. logger.info('data.zip is unzipped')

        return 

    def zip_data(self) -> None : 
        '''
        save the current dataset folder into data.zip
        '''

        folder= Path('dataset/')
        output_zip_folder = 'data.zip'

        with zipfile.ZipFile(output_zip_folder, 'w', compression= zipfile.ZIP_DEFLATED) as zip_ref: 
            for file in folder.rglob('*'): 
                if file.is_file(): # ignores subdirectories 
                    zip_ref.write(file, arcname=file.relative_to(folder))
                    # relative to keep internal folder structure 
        return 

    
    def processing(self) -> None: 
        '''
        load in original data
        process target 
        split data to xtrain, xtest, ytrain, ytest
        process inputs 
            fit transform on xtrain 
            transform on xtest 
        '''

        records= pd.read_csv(ConstantFilenames.loan_record)
        x= records.drop(labels= ['LoanApproved'], axis = 1, inplace = False )
        y = records[['LoanApproved']]


        # split the data 
        xtrain, xtest, ytrain, ytest= train_test_split(x, y, test_size=.3, 
                        random_state= 1, shuffle = True, 
                        stratify= y) # classification, keep frequencies the same 
        
        # transformations on x 
            # transformations on y not needed 
        xtrain, x_pipeline= self.pipeline(xtrain) # this does fit transform 
        xtest= x_pipeline.transform(xtest)

        # now the data transformations are done 
            # train test split shuffle done for each call of DataProcessing.driver
            # save the following: y_pipeline, x_pipeline, xtrain, xtest, ytrain, ytest
        self.saving_data(None, x_pipeline, xtrain, xtest, ytrain, ytest)



    ### processing functions 
    def saving_data(self, y_pipeline: BaseEstimator|None , x_pipeline: BaseEstimator|None, 
                    xtrain: pd.DataFrame, xtest: pd.DataFrame, 
                    ytrain: pd.DataFrame, ytest: pd.DataFrame, 
                    augmented_data:bool = False) -> None : 
        '''
        this saves multiple things: 
            pipelines to pkl files 
            each df to its own csv file 
            makes tensors of each df and saves into 1 pytorch pt file (faster loading)
        '''

        # save pipelines 
            # note: need to use cloudpickle to save since there are custom methods/classes and also lambda is used 
            # cloudpickle is more thourough in saving than pickle 
        if y_pipeline: 
            with open('dataset/processed/y_pipeline.pkl', 'wb') as file: 
                cloudpickle.dump(y_pipeline, file ) 
        if x_pipeline:
            with open('dataset/processed/x_pipeline.pkl', 'wb') as file: 
                cloudpickle.dump(x_pipeline, file )
        self.logger.debug('saved pipelines')


        # save data as csv 
        xtrain.to_csv('dataset/processed/xtrain.csv', index= False)
        xtest.to_csv('dataset/processed/xtest.csv', index= False)
        ytrain.to_csv('dataset/processed/ytrain.csv', index= False)
        ytest.to_csv('dataset/processed/ytest.csv', index= False)

        # save data as tensors (float 32 for inputs, long for targets)
        torch_data = {
            'xtrain': torch.tensor(xtrain.values, dtype = torch.float32), 
            'xtest': torch.tensor(xtest.values, dtype = torch.float32), 
            'ytrain': torch.tensor(ytrain.values, dtype = torch.long), 
            'ytest': torch.tensor(ytest.values, dtype = torch.long)
        }

        # in either original or augmented data, the augmented baseline gets set to regular data 
        if not augmented_data: 
            torch.save(torch_data ,ConstantFilenames.data_filename.value) # 'dataset/processed/torch_data.pt'
        torch.save(torch_data ,ConstantFilenames.augmented_data_filename.value)

        self.logger.debug(f'saved data for {"torch_data" if not augmented_data else "augmented torch data only"}')

        # save the statistics 
        if not augmented_data: 
            self.saving_data_statistics(torch_data, False ) # set current data statistics 
        self.saving_data_statistics(torch_data, True ) # reset base for augmented data too 

        return 

    def saving_data_statistics(self, torch_data:dict [str, torch.Tensor], augmented_data: bool   ) -> None : 
        '''
        save the statistics for the xtrain now, this will be used for data drift 
        z drift scores are with: means and sd of current dataset 
        '''
        if not augmented_data: 
            path = Path( ConstantFilenames.data_statistics.value )
        else: 
            path =Path (ConstantFilenames.augmented_data_statistics.value )

        data = torch_data['xtrain']     
        
        statistics = {'shape': list(data.shape), 
                      'mean': data.mean(dim=0).cpu().tolist(), # to cpu if data is on gpu 
                      'standard_deviation' : data.std(dim =0 ).cpu().tolist()}

        with path.open('w', encoding = 'utf-8') as opened_file: 
            # json.dump(statistics, opened_file, ensure_ascii=False)
            opened_file.write(json.dumps(statistics, indent = 4, ensure_ascii=False))

        self.logger.debug(f'saved statistics for {"current training torch data" if not augmented_data else "augmented torch data"}')
        return 


    def pipeline(self, data: pd.DataFrame) -> tuple[pd.DataFrame, BaseEstimator] : 
        '''
        this is the pipeline for loan.csv 
        this does both the encoding and scaling steps 
        '''

        def preprocess(data: pd.DataFrame) -> pd.DataFrame: 
            # always make copy 
            data = data.copy(deep = True)

            data['ApplicationDatetime'] = pd.to_datetime(data['ApplicationDate'])

            data['year'] = data['ApplicationDatetime'].dt.year
            data['month'] = data['ApplicationDatetime'].dt.month
            data['dayofweek'] = data['ApplicationDatetime'].dt.dayofweek

            # print('min and max for year, month, dayofweek')
            # print(data['year'].min(), data['year'].max())
            # print(data['month'].min(), data['month'].max())
            # print(data['dayofweek'].min(), data['dayofweek'].max())


            # drop ApplicationDatetime and ApplicationDate, and also risk score 
                # ('dropping', 'drop', [ 'ApplicationDatetime' , 'ApplicationDate'] )
            data.drop(labels = ['ApplicationDatetime', 'ApplicationDate', 'RiskScore'], axis = 1, inplace =True )
            
            return data 

        preprocess_time = FunctionTransformer(preprocess)


        education_levels = ['High School','Associate', 'Bachelor', 'Master', 'Doctorate']
        encode = ColumnTransformer(
            transformers=[
                ('onehot', OneHotEncoder(sparse_output=False), [ 'EmploymentStatus','MaritalStatus', 'HomeOwnershipStatus', 'LoanPurpose' ]), 
                ('ordinal', OrdinalEncoder(categories=[education_levels]), ['EducationLevel']), 

                # this is baseline spline transformer, but improve it by setting number of knots depending on min and max 
                    # uniform = automatic start and end of spline depending on min and max 
                # ('app_datetime', SplineTransformer(knots='uniform', extrapolation='periodic', include_bias=False), ['year', 'month', 'dayofweek']) 
                # false include bias bc nn already have built in bias

                # custom n knots depending on min and max values for datetime 
                    # around 55 years timespan = 5 year blocks wanted = 11 blocks = 13 nknots (-1 for gap, -1 for false include bias)
                # ('year',  SplineTransformer(n_knots = 13, knots='uniform', extrapolation='periodic', include_bias=False), ['year']), 
                    # this is better idea: use minmax scaling for year b.c there are no cycles 
                ('year', 'passthrough', ['year']), 
                
                    # per season = 4 blocks = 6 nknots 
                ('month',  SplineTransformer(n_knots = 6, knots='uniform', extrapolation='periodic', include_bias=False), ['month']), 
                    # split into 3 = 5 nknots
                ('dayofweek',  SplineTransformer(n_knots = 5, knots='uniform', extrapolation='periodic', include_bias=False), ['dayofweek']), 

                
            ], 
            remainder='passthrough', 
            verbose_feature_names_out=False 
        ).set_output(transform='pandas')




        # scaling 
        standard= ['Age','CreditScore','Experience', 'CreditCardUtilizationRate', 
                'NumberOfOpenCreditLines', 'PaymentHistory', 'JobTenure',  'BaseInterestRate', 'InterestRate']
        minmax = ['LoanDuration', 'NumberOfDependents', 'NumberOfCreditInquiries', 'LengthOfCreditHistory',]
        power = ['MonthlyDebtPayments', 'TotalDebtToIncomeRatio',  'AnnualIncome','LoanAmount', 'MonthlyIncome' ]
        quantile = ['SavingsAccountBalance', 'CheckingAccountBalance', 'TotalAssets', 'TotalLiabilities', 'NetWorth','MonthlyLoanPayment' ]

        scaling = ColumnTransformer(transformers = [
            ('standard', StandardScaler(), standard + ['EducationLevel']), 
            ('minmax', MinMaxScaler(), minmax + ['year']), 
            ('power', PowerTransformer(method='yeo-johnson'), power), 
            ('quantile', QuantileTransformer(), quantile)
        ], 
        remainder= 'passthrough', 
        verbose_feature_names_out=False).set_output(transform='pandas')


        pipeline  = Pipeline(
            steps = [
                ('preprocess_time', preprocess_time), 
                ('encode', encode), 
                ('scaling', scaling)
            ]
        )
        temp = pipeline.fit_transform(data)

        return temp, pipeline 



