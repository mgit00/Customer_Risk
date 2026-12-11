import logging

from utils.constants import ConstantFilenames

import matplotlib.pyplot as plt 

from utils.schemas import ModelTrainingBasemodel
from torch import load as torchload

plt.set_loglevel('warning')

class Plotting: 
    '''
    this class is used for plotting 
    '''

    def __init__(self): 
        # self.args= args 

        self.logger= logging.getLogger('main_logger')
    
    def kmeans_elbow_curve(self, kstart, kend, inertias): 
        x = range(kstart, kend + 1)
        y  = inertias 

        plt.plot(x, y)
        plt.title('Elbow Curve for KMeans')
        plt.xlabel('Number of Clusters')
        plt.xticks(x, rotation= 45)
        plt.savefig(ConstantFilenames.elbow_curve_for_kmeans)
        self.logger.info('kmeansplot saved to: ' + ConstantFilenames.elbow_curve_for_kmeans)
        # plt.show ()
        # # add to args 
        # self.args.others['plot_files'].append(self.args.elbow_curve_for_kmeans)

        plt.close('all')

    def nn_plotting(self, args: ModelTrainingBasemodel , state: dict ): 
        '''
        neural net plotting 
        info needed: 
            - epochs 
            losses 
            testlosses 

            if loss_func_mode == cel: 
                accuracy 
                testaccuracy 
                f1 
                testf1 
        '''

        self.logger.debug('plotting started')

        # create the plot 
        plt.plot(range(state['epochs']), state['losses'], label = 'Train Losses' )
        plt.plot(range(state['epochs']), state['losses_test'], label = 'Test Losses' )
        
        plt.title('Train and Test Losses for: ' + args.model_type.name + ' '  + 'classification')
        plt.xlabel('Epochs')
        plt.xticks(rotation= 30)
        plt.legend()

        filename = args.plot_filepath + 'losses.png'
        plt.savefig(filename) # can also do in utils if wanted
        self.logger.info('plot saved to: ' + filename)
        # # plt.show()
        # self.args.others['plot_files'].append(filename)


        if state['mode'] =='cel':
            plt.close('all') 
            self.plot_accuracy(args, state)
            plt.close('all')
            self.plot_f1score(args, state)

        plt.close('all')
        return 
    
    def plot_accuracy(self, args,  state): 
        ''' for cel loss '''
        # create the plot 
        plt.plot(range(state['epochs']), state['accuracy'], label = 'Train Accuracy' )
        plt.plot(range(state['epochs']), state['accuracy_test'], label = 'Test Accuracy' )
        
        plt.title('Train and Test Accuracy for: ' + args.model_type.name + ' '  + 'classification')
        plt.xlabel('Epochs')
        plt.xticks(rotation= 30)
        plt.legend()

        filename= args.plot_filepath + 'accuracy.png'
        plt.savefig(filename) # can also do in utils if wanted
        self.logger.info('plot saved to: ' + filename)
        # plt.show()
        return 

    def plot_f1score(self, args, state): 
        ''' for cel loss '''
        # create the plot 
        plt.plot(range(state['epochs']), state['f1score'], label = 'Train F1 Score' )
        plt.plot(range(state['epochs']), state['f1score_test'], label = 'Test F1 Score' )
        
        plt.title('Train and Test F1 Score for: ' + args.model_type.name + ' '  + 'classification')
        plt.xlabel('Epochs')
        plt.xticks(rotation= 30)
        plt.legend()

        filename= args.plot_filepath + 'f1score.png'
        plt.savefig(filename) # can also do in utils if wanted
        self.logger.info('plot saved to: ' + filename)
        # plt.show()
        return 


    def combine_all_plots(self, * model_basemodels: ModelTrainingBasemodel): # list of filenames  
        ''' this function combines all loss plots, making it easier to display in api '''

        fig, axes = plt.subplots(1, len(model_basemodels), figsize = (10, 6))

        # makes sure that  is always iterable even if only 1 model is passed
        if len(model_basemodels) == 1:
            axes = [axes]

        # get all loss data from each of the models 
            # use mmap = true for keeping the file in virtual memory instead of copying all tensors into RAM
        # for model in model_basemodels: # plots everythiong on 1 plot 
        for ax, model in zip (axes, model_basemodels):  
            # load into virtual memory 
            state= torchload(model.model_filename, weights_only=False, mmap = True)
             
            # get loss_data 
            ax.plot(range(state['epochs']), state['losses'], label = 'Train Losses' )
            ax.plot(range(state['epochs']), state['losses_test'], label = 'Test Losses' )
                    
            # set plot details 
            ax.set_title(f'Train and Test Losses for: {state["args"].model_type.name}' )
            ax.set_xlabel('Epochs')
            ax.set_ylabel("Loss")
            ax.tick_params(axis="x", rotation=30)
            ax.legend()


        fig.suptitle("Train vs. Test Loss for Each Model", fontsize=15, fontweight="bold")
        plt.tight_layout()
        # plt.show()
        fig.savefig(ConstantFilenames.all_model_losses_plot, bbox_inches="tight")
        self.logger.info('full plot saved to: ' + ConstantFilenames.all_model_losses_plot)