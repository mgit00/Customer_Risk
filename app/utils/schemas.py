
from pydantic import BaseModel, model_validator, PrivateAttr, computed_field, Field
from typing import Literal # Self, for 3.11 or higher 

from utils.constants import ModelType

from src.model_scripts.models import SLP, FNN, KMeansFNN, AutoencoderFNN

# DONE make classes for settings, data processing, and model training- used for configuration

class ConfigSettingsBasemodel(BaseModel): 
    '''
    no need to read in .env file here, there is no api key or personal info
    it is enough just to specify the basemodel and read in the data 
    # TODO create .env pipeline if api key gets made 
    '''
    logger_level: Literal['info', 'debug']


class CustomerAttributes(BaseModel): 
    '''
    create customer attribute model used for the fastapi connection

    # instantiate with ** {dictionary}
    # access with CustomerAttributes_instance.key_value 
    '''
    application_year: int = Field(default = 2026, ge= 2017, le = 2072) 
    application_month: int = Field(default = 1, ge=1, le=12)
    application_day: int = Field(default=1, ge= 1, le= 31)
    # ApplicationData: str = PrivateAttr(default = '')

    # @model_validator(mode = 'after')
    # def add_in_defaults(self) ->'CustomerAttributes':  # Self: or -> 'CustomerAttributes' : 
    #     '''
    #     using model validator to auto populate the 
    #     '''
    #     self.ApplicationDate= f'{self.application_year}-{self.application_month}-{self.application_day}'
    #     return self 
    @computed_field 
    @property 
    def ApplicationDate(self)-> str:  # will be provided with model_dump(), but not in api 
        return f'{self.application_year}-{self.application_month}-{self.application_day}'


    Age: int = Field(default = 40, ge=0) 
    AnnualIncome: int = Field(default = 39948, ge=0) 
    CreditScore: int = Field(default = 617, ge=0) 
    EmploymentStatus: Literal['Employed', 'Self-Employed', 'Unemployed'] = 'Employed'
    EducationLevel: Literal['High School','Associate', 'Bachelor', 'Master', 'Doctorate'] = 'Master'
    Experience: int = Field(default = 22, ge=0) 
    LoanAmount: int = Field(default = 13152, ge=0) 
    LoanDuration: int = Field(default = 48, ge=0) 
    MaritalStatus: Literal['Married', 'Single', 'Divorced', 'Widowed']= 'Married'
    NumberOfDependents: int = Field(default = 2, ge=0) 
    HomeOwnershipStatus: Literal['Own', 'Mortgage', 'Rent', 'Other']= 'Own'
    MonthlyDebtPayments: int = Field(default = 183, ge=0) 
    CreditCardUtilizationRate: float = Field(default = 0.354418, ge=0) 
    NumberOfOpenCreditLines: int = Field(default = 1, ge=0) 
    NumberOfCreditInquiries: int = Field(default = 2, ge=0) 
    DebtToIncomeRatio: float = Field(default = 0.358336, ge=0, le= 1) 
    BankruptcyHistory: int = Field(default = 0, ge=0) 
    LoanPurpose: Literal['Home', 'Debt Consolidation', 'Education', 'Other', 'Auto']= 'Home'
    PreviousLoanDefaults: int = Field(default = 0, ge=0) 
    PaymentHistory: int = Field(default = 29, ge=0) 
    LengthOfCreditHistory: int = Field(default = 9, ge=0) 
    SavingsAccountBalance: int = Field(default = 7632, ge=0) 
    CheckingAccountBalance: int = Field(default = 1202, ge=0) 
    TotalAssets: int = Field(default = 146111, ge=0) 
    TotalLiabilities: int = Field(default = 19183, ge=0) 
    MonthlyIncome: float = Field(default = 3329.000000, ge=0) 
    UtilityBillsPaymentHistory: float = Field(default = 0.724972, ge=0, le= 1) 
    JobTenure: int = Field(default = 11, ge=0) 
    NetWorth: int = Field(default = 126928, ge=0) 
    BaseInterestRate: float = Field(default = 0.199652, ge=0) 
    InterestRate: float = Field(default = 0.227590, ge=0) 
    MonthlyLoanPayment: float = Field(default = 419.805992, ge=0) 
    TotalDebtToIncomeRatio: float = Field(default = 0.181077, ge=0) 

    @computed_field
    @property
    def RiskScore(self) -> int: 
        ''' not used, just needed for pipeline transformation'''
        return 0 

class KMeansExplorationBasemodel(BaseModel): 
    '''
    this model is used to explore choices of k for the kmeans model
    '''
    # get filename for where data is saved 
    k_values : tuple[int, int] = (2, 30)



class ModelParamsBasemodel(BaseModel): 
    '''
    this contains the fields which are accessible through the api 
    it will be subclasses with non accessible vars below 
    '''

    # ### training loop specifications ------ 
    # load_model: bool = False  # decide to continue training from loaded model 

    batch_size: int = 64 # 32 1000 before, causing majority class collapse 
    lr: float = .0001 
    
    max_epochs: int = 100
    # not needed for all models
    hidden_sizes :list[int] = [30, 20 ]
    k_value: int| None = 11 
    autoencoder_embedding_size: int = 16 

    patience: int = 5
    min_delta: float = .005



'''
for the training specifications to be done, there are some fields which are dependent on others 
this means that the best thing to do is inherit basemodel classes 
the api will take in the input basemodel 
    then, it will apply it to the larger model training basemodel to apply transfomations
NOTE this seems to be the best way to do this, can adjust later on as needed 
'''
class ModelTrainingBasemodel(ModelParamsBasemodel): # subclass 
    '''
    this model is to be used in the api endpoint intake 
    then, the api function will transform it to the larget model training basemodel 
        this applies the needed transformations 
        without confusing the user with too many options 

    # CALL note that all fields have defaults, can call with ModelTrainingBasemodel() 
    '''
    # refer with either name or call 
    model_type: ModelType = ModelType.slp # CALL with .name or .value as needed     

    

    input_size: int = 53 # doesnt come up in api, but does show up in model dump 
    output_size: int = 2
    
    # @computed_field 
    # @property 
    # def model_definition(self): # -> returns model 
    #     ''' 
    #     this defines the models and returns it 
    #     '''
    #     if self.model_type == ModelType.slp: 
    #         return SLP(input_size = self.input_size, output_size= self.output_size)
    #     elif self.model_type == ModelType.fnn: 
    #         return FNN( self.input_size, self.hidden_sizes, self.output_size)
    #     elif self.model_type== ModelType.kmeans_fnn: 
    #         # +1 input size for the cluster labels generated from the k means algo 
    #         return KMeansFNN(self.k_value, self.input_size + 1 , self.hidden_sizes, self.output_size)
    #     else: # self.model_type == ModelType.autoencoder_fnn: 
    #         return AutoencoderFNN(self.k_value, self.input_size, self.hidden_sizes, self.output_size)
    
    
    @computed_field
    @property 
    def kmeans_model_filename(self) -> str: # optionally used in code depending on model
        ''' associated kmeans trained model'''
        return f'data_saved/trained_models/{self.model_type.name}/kmeans_model.pt' 
    
    @computed_field # made on the fly after class init, not stored in memory
    @property # python function to make calls to functions without ()
    def model_filename(self) -> str: # type 
        ''' nn trained model '''
        return f'data_saved/trained_models/{self.model_type.name}/model.pt'

    @computed_field
    @property 
    def plot_filepath(self) -> str: 
        ''' model training plots '''
        # the last filename is ignored, so add this for correct path 
        # this is done in plotting function, contains plot name and .csv extension 
        return f'data_saved/trained_models/{self.model_type.name}/plot_' 
    

    

        

    '''
    notes: 
    trying to use model validator for dynamic changes 
    can have multiples of them, either in before or after mode
    can also use field validator 
        this uses classmethod because it is done before the class is created 
        model validator is done after the class is created, so it can use self -> self / str(class name)
    can also try ClassVar or PrivateAttr or computed_field and property 
    '''
    # model_name: str | None  = None # optional to pass in, but can be made into default later on 
    # @model_validator(mode = 'after')
    # def add_in_defaults(self) ->'ModelTrainingBasemodel':  # Self: or -> 'ModelTrainBasemodel' : 
    #     if not self.model_name: # recieves optional none 
    #         # then get the default filename associated with the model type 
    #         self.model_name = self.model_type.value # string 
    #     return self 

    # model validator run after the class is spun up, and then kept in memory 
    # for unchanging vars to be stored in memory, use private/class attr - not available in modeldump
        # priavte is for specific instance, class is for when the class file is imported 
    # can also do model validator with None init, but this allows user to input their values 
    # other way is to use computed field and property to bring vars not read in 
        # through model dump (private/class attr) and bring it to the readable front 
    # filepaths will be based on modelname 

    # these fields will be automatically specified below, no need to write out, they will be overridden anyways
    # model_filename : str|None  = None 
    # plot_filepath: str|None = None 
    # @model_validator(mode = 'after')
    # def add_in_defaults(self) ->'ModelTrainingBasemodel':  # Self: or -> 'ModelTrainBasemodel' : 
    #     '''
    #     use model validator to auto populate the model filename and plotpath
    #     base the file name and plot nambe based on the model_name 
    #     '''
    #     self.model_filename = f'model_info/saved_models/model_{self.model_name}.pt'
    #     self.plot_filepath = f'images/nn_plots/{self.model_name}' # .csv added in code # TODO 

    #     return self 


    # privateattr is made after class init and stored in memory
        # computedfield + property is made on the fly and not stored in memory, accessible after init only 
    # private_model_filename: str = PrivateAttr(default = '') # note can remove, no need to set seperate private var definition 
    

  




    
class DriftDataBasemodel(BaseModel): 
    '''
    this will be used in api call to see how the data should be drifted
    '''
    # ge = greater than or equal to, gt= greater than 

    sample_percentage: int = Field(default = 10, gt= 0 , lt= 100  )
    shift_multiplicative: float = Field (default = .10, ge=-3, le= 3) # default = +.1 of standard deviation


    # can be set later on if wanted: 
    _gaussian_mixture_components: int = PrivateAttr(default= 1 ) # n_compnents for gaussian misture 
        # controls how many curves the data will have 







