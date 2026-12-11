

'''
to be used for fastapi 

connected to src/main.py 
''' 

# NOTE important call below 
# to prevent crashes for fastapi 
import matplotlib 
matplotlib.use('Agg') # switches it to a non-interactive image-only backend so it generates plots in memory
# this doesn't do pop up windows 

from fastapi import FastAPI, Request , HTTPException, Depends
from fastapi.responses import FileResponse

from contextlib import asynccontextmanager

from src.main_driver import MainDriver
from utils.schemas import CustomerAttributes, KMeansExplorationBasemodel, ModelTrainingBasemodel, DriftDataBasemodel
from utils.constants import ConstantFilenames
from src.data_scripts.drift_data import DriftData
from src.data_scripts.data_processing import DataProcessing

from typing import Literal
import json 
from pathlib import Path 


@asynccontextmanager
async def project_lifespan(app:FastAPI): 
    print('lifespan starting')
    # get through request.app.state.class calls 
    app.state.main_driver = MainDriver()

    # start logging, unzip files, make file paths 
    app.state.main_driver.start_app()

    # spin up api 
    yield 

    # if needed, close driver 
    # just zip paths into data.zip 
    DataProcessing().zip_data()


    print('lifespan closing ')




app = FastAPI(title = 'Customer Risk API', 
              lifespan= project_lifespan) # import this in main file 


# calls 
'''
calcualte customer risk - get 
process data - post 
explore k values - post 
train model - put 
add to data # TODO - put 

get = retrieve, no request body 
post = create new or trigger action 
put = replace existing item 
'''

@app.get('/')
def starting(): 
    return 'base api is set up and accessible'

# for prediction
@app.put('/customer_risk/') # {customer} inferred 
def prediction_pipeline(request: Request, customer: CustomerAttributes = Depends()): 
    '''
    this is called for the prediction step of the fastapi 
    the prediction will be done for the customer specified 
    it will return the customer risk to the bank
    then, the bank can either approve or deny the credit application using that information 
    '''
    # note logger will initialized in main.py, use that to update during the prediction process 

    success, value = request.app.state.main_driver.calculate_customer_risk(customer)
    if not success: 
        raise HTTPException(status_code= 404, 
                            detail = value )
 
    return 'model predicts: ' + value 


@app.post('/data_management/process_data/')
# def processing_data(request: Request, drift_data: bool, drift_settings: DriftDataBasemodel = DriftDataBasemodel() ): 
def processing_data(request: Request, drift_data: bool, drift_settings: DriftDataBasemodel = Depends() ): 
    '''
    this is called for putting the data through the processing pipeline
        creates the processing pipeline 
    if setting drift_data, then it shifts data 
    '''
    request.app.state.main_driver.process_data( drift_settings if drift_data else None)

    return 'original data is processed' if not drift_data else 'data is augmented'

@app.post('/data_management/data_drift/')
def data_drifting(option: Literal['check_if_data_drifted', 'incorporate_drift', 'view_drift_stats']): 
    if option == 'check_if_data_drifted': 
        # checking 
        return DriftData.check_drift()[1]
    elif option== 'incorporate_drift': # incorporating data 
        DriftData.overwrite_drift()
        return 'data drift is incorporated into data, now retrain models'
    else: 
        # just return json loads 
        current_path = Path( ConstantFilenames.data_statistics.value )
        augmented_path = Path (ConstantFilenames.augmented_data_statistics.value )
        
        with current_path.open('r', encoding = 'utf-8') as open_file: 
            current = json.load(open_file)
        with augmented_path.open('r', encoding = 'utf-8') as open_file: 
            augmented = json.load(open_file) 

        return {'current dataset': current, 'drifted dataset': augmented}


@app.post('/models/explore_kvalues/') # kmeans_args inferred 
def exploring_kvalues(request: Request, kmeans_args: KMeansExplorationBasemodel = Depends()): 
    '''
    view kmeans algorithm at different k values 
    '''
    request.app.state.main_driver.explore_kvalues(kmeans_args)

    # at this point, the image for the args is guaranteed to be in the directory 
        # this is in constant filenames 
    image= ConstantFilenames.elbow_curve_for_kmeans
    return FileResponse(image, media_type= 'image/png')



@app.post('/models/train_model/') # args inferred 
def training_model(request: Request, training_args: ModelTrainingBasemodel= Depends()): # can do Annotated[ModelTrainingBasemodel, Form()]
    '''
    train the model 
    '''
    # run the training pipeline 
    request.app.state.main_driver.train_model(training_args)

    # return the loss image 
    return FileResponse(training_args.plot_filepath + 'losses.png', media_type = 'image/png')





@app.post('/train_models/slp/')
def temp(request: Request, training_args)

    if config.model_type == 'slp': 

