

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
from utils.schemas import CustomerAttributes, KMeansExplorationBasemodel, ModelParamsBasemodel, DriftDataBasemodel, ModelTrainingBasemodel
from utils.constants import ConstantFilenames
from src.data_scripts.drift_data import DriftData
from src.data_scripts.data_processing import DataProcessing
from utils.constants import ModelType
from utils.plotting import Plotting

from typing import Literal
import json 
from pathlib import Path 
# from mangum import Mangum 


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
def prediction_pipeline(request: Request, model_type: ModelType, customer: CustomerAttributes = Depends()): 
    '''
    Given a customer, their credit application is evaluated 
    '''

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

@app.post('/data_management')
def manage_data(request: Request, option: Literal['reset_to_original_data', 'drift_data'], drift_settings: DriftDataBasemodel = Depends()): 
    '''
    This function manages the data. 
    This is best used to simulate the way in which data will natually drift over time. 
    '''
    
    '''
    this function manages data 
    this will be called by the user 
    the options are to:  
        -reset the data to the original data and perform processing 
        - or to drift the existing data
    '''
    if option == 'reset_to_original_data': 
        request.app.state.main_driver.process_data(drift_data = None)

    else: # option to drift data 
        request.app.state.main_driver.process_data(drift_data = drift_settings)

    # just return json loads 
    current_path = Path( ConstantFilenames.data_statistics.value )
    augmented_path = Path (ConstantFilenames.augmented_data_statistics.value )
    
    with current_path.open('r', encoding = 'utf-8') as open_file: 
        current = json.load(open_file)
    with augmented_path.open('r', encoding = 'utf-8') as open_file: 
        augmented = json.load(open_file) 

    return {'status' : 'original data is processed' if option == 'reset_to_original_data' else 'data is augmented', 
             'current dataset': current, 'drifted dataset': augmented}


@app.post('/update_model_training')
def automatic_training(specified_training_args: ModelParamsBasemodel= Depends()): # removed request for lambda handler
    '''
    This automatrically retrains all models if data has drifted too far. 
    In the case that the data has drifted, the augmented data will be incorporated into training data. 
    '''

    '''
    this does automatic model retraining depending on the state of the data 
    this is called by the deploiyment service automatically 
    synchronous functions, try to do assynchronous def later on to prevent freezing of api # TODO 
    
    can try StreamingResponse with yield later on if updating withoug swaggerui, but uncessary for now 
    '''

    # adjust training args to get full args 
    training_args = ModelTrainingBasemodel(** specified_training_args.model_dump()) # turn into dict and process through subclass
    
    # run the steps 
    # check if data has drifted 
    checking_drift, message= DriftData.check_drift()

    if checking_drift: # True, significant drift 
        pass  
    else: # no significant drift 
        return message

    # there is significatn drift, so incorporate data  
    DriftData.overwrite_drift()


    print(f'training args: {training_args.model_dump()}')
    # data is incorporated, now retraining models, each gets its own instance of basemodel as filenames are associated with it 
    slp = ModelTrainingBasemodel(** specified_training_args.model_dump(), model_type=ModelType.slp)
    fnn= ModelTrainingBasemodel(** specified_training_args.model_dump(), model_type=ModelType.fnn)
    kmeans_fnn= ModelTrainingBasemodel(** specified_training_args.model_dump(), model_type=ModelType.kmeans_fnn)
    autoencoder_fnn =ModelTrainingBasemodel(** specified_training_args.model_dump(), model_type=ModelType.autoencoder_fnn)

    # request.app.state.main_driver.train_model(slp)
    # request.app.state.main_driver.train_model(fnn)
    # request.app.state.main_driver.train_model(kmeans_fnn)
    # request.app.state.main_driver.train_model(autoencoder_fnn)
    main_driver= MainDriver()
    main_driver.train_model(slp)
    main_driver.train_model(fnn)
    main_driver.train_model(kmeans_fnn)
    main_driver.train_model(autoencoder_fnn)


    # make plot with all of the models data 
    Plotting().combine_all_plots(slp, fnn, kmeans_fnn, autoencoder_fnn)


    return FileResponse(ConstantFilenames.all_model_losses_plot, media_type = 'image/png', 
                        headers= {
                            'messages': json.dumps([message, 'data augmented with drifted data', 'all models are retrained and saved'])
                        })


@app.post('/peek/data_drift/')
def data_drifting(option: Literal['check_if_data_drifted', 'incorporate_drift', 'view_drift_stats']): 
    '''
    This is a helper function to peek at the states of the data and manually incorporate dirft
    '''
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


@app.post('/peek/explore_kvalues/') # kmeans_args inferred 
def exploring_kvalues(request: Request, kmeans_args: KMeansExplorationBasemodel = Depends()): 
    '''
    This function produces the elbow curve for different K for the KMeans algorithm. 
    This gives insight on which k value to choose when training the hybrid KMeans FNN model
    '''

    '''
    view kmeans algorithm at different k values 
    '''
    request.app.state.main_driver.explore_kvalues(kmeans_args)

    # at this point, the image for the args is guaranteed to be in the directory 
        # this is in constant filenames 
    image= ConstantFilenames.elbow_curve_for_kmeans
    return FileResponse(image, media_type= 'image/png')



# # for lambda AWS, it gives lambda json events, but fastapi needs standard web requests 
# # mangum translates this 
# api_handler = Mangum(app)