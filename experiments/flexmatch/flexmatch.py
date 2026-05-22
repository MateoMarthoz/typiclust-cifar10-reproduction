# import needed library
import os
import sys

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.append(root_dir)

import logging
import random
import warnings

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import matplotlib.pyplot as plt

from utils import net_builder, over_write_args_from_file
from train_utils import get_optimizer, get_cosine_schedule_with_warmup
from models.flexmatch.flexmatch import FlexMatch
from datasets.ssl_dataset import SSL_Dataset
from datasets.data_utils import get_data_loader

from al.typiclust import tpcrp_selection


def main_worker(gpu, args):

    global best_acc1
    args.gpu = gpu

    # random seed has to be set for the syncronization of labeled data sampling in each process.
    assert args.seed is not None
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cudnn.deterministic = True

    # SET flexmatch: class flexmatch in models.flexmatch
    args.bn_momentum = 1.0 - 0.999
    _net_builder = net_builder(args.net,
                                   args.net_from_name,
                                   {'first_stride': 2 if 'stl' in args.dataset else 1,
                                    'depth': args.depth,
                                    'widen_factor': args.widen_factor,
                                    'leaky_slope': args.leaky_slope,
                                    'bn_momentum': args.bn_momentum,
                                    'dropRate': args.dropout,
                                    'use_embed': False,
                                    'is_remix': False},
                                   )

    model = FlexMatch(_net_builder,
                     args.num_classes,
                     args.ema_m,
                     args.T,
                     args.p_cutoff,
                     args.ulb_loss_ratio,
                     args.hard_label,
                     num_eval_iter=args.num_eval_iter)


    # SET Optimizer & LR Scheduler
    ## construct SGD and cosine lr scheduler
    optimizer = get_optimizer(model.model, args.optim, args.lr, args.momentum, args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer,
                                                args.num_train_iter,
                                                num_warmup_steps=args.num_train_iter * 0)
    ## set SGD and cosine lr on flexmatch
    model.set_optimizer(optimizer, scheduler)

    # SET Devices=
    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model.model = model.model.cuda(args.gpu)

    import copy
    model.ema_model = copy.deepcopy(model.model)

    cudnn.benchmark = True
 
    # Construct Dataset & DataLoader
    if args.al == 'Random':
        fixmatch_index = [
            [7408, 8148, 9850, 10361, 33949, 36506, 37018, 45044, 46443, 47447], 
            [5022, 8193, 8902, 9601, 25226, 26223, 34089, 35186, 40595, 48024], 
            [7510, 13186, 14043, 21305, 22805, 31288, 34508, 40470, 41493, 45506], 
            [9915, 9978, 16631, 19915, 28008, 35314, 35801, 36149, 39215, 42557], 
            [6695, 14891, 19726, 22715, 23999, 34230, 46511, 47457, 49181, 49397], 
            [12830, 20293, 26835, 30517, 30898, 31061, 43693, 46501, 47310, 48517], 
            [1156, 11501, 19974, 21963, 32103, 42189, 46789, 47690, 48229, 48675], 
            [4255, 6446, 8580, 11759, 12598, 29349, 29433, 33759, 35345, 38639]]
        index = fixmatch_index[-args.seed - 1]
        print("10 labels for cifar10")
    elif args.al == 'TPC-RP':
        print('Running Typiclust')
        initial_labeled = []
        index = tpcrp_selection(initial_labeled=initial_labeled, query_budget=args.num_labels)
        print(f'Query indices: {index}')
    else:
        print('Sampling method not implemented.')


    train_dset = SSL_Dataset(args, alg='flexmatch', name=args.dataset, train=True,
                            num_classes=args.num_classes, data_dir=args.data_dir)
    lb_dset, ulb_dset = train_dset.get_ssl_dset(args.num_labels, index=index)
    _eval_dset = SSL_Dataset(args, alg='flexmatch', name=args.dataset, train=False,
                            num_classes=args.num_classes, data_dir=args.data_dir)
    eval_dset = _eval_dset.get_dset()

    
    loader_dict = {}
    dset_dict = {'train_lb': lb_dset, 'train_ulb': ulb_dset, 'eval': eval_dset}

    loader_dict['train_lb'] = get_data_loader(dset_dict['train_lb'],
                                              args.batch_size,
                                              data_sampler=args.train_sampler,
                                              num_iters=args.num_train_iter,
                                              num_workers=args.num_workers)

    loader_dict['train_ulb'] = get_data_loader(dset_dict['train_ulb'],
                                               args.batch_size * args.uratio,
                                               data_sampler=args.train_sampler,
                                               num_iters=args.num_train_iter,
                                               num_workers=4 * args.num_workers)

    loader_dict['eval'] = get_data_loader(dset_dict['eval'],
                                          args.eval_batch_size,
                                          num_workers=args.num_workers,
                                          drop_last=False)

    ## set DataLoader and ulb_dset on FlexMatch
    model.set_data_loader(loader_dict)

    model.set_dset(ulb_dset)

    # START TRAINING of flexmatch
    trainer = model.train
    eval_dict = trainer(args)

    logging.warning(f"GPU {args.rank} training is FINISHED")

    return eval_dict

def main(args):
    methods = ['TPC-RP', 'Random']
    num_runs = 3
    # Structure to hold results for each method
    results = {method: {'eval_history': [], 'final_acc': []} for method in methods}

    for method in methods:
        args.al = method  # override the method selection
        for run in range(num_runs):
            if args.gpu is not None:
                warnings.warn('You have chosen a specific GPU. This will completely '
                              'disable data parallelism.')
            print(f"Running method '{method}', run {run+1}/{num_runs}")
            # Run the experiment for the current method and run
            eval_dict = main_worker(args.gpu, args)
            
            # Append the evaluation history and final top-1 accuracy
            results[method]['eval_history'].append(eval_dict['eval_history'])
            results[method]['final_acc'].append(eval_dict['eval/top-1-acc'])

    # Plot the Evaluation Curves
    plt.figure(figsize=(10, 6))
    for method in methods:
        all_runs = results[method]['eval_history']
        iterations = [t for t, acc in all_runs[0]] 
        # Convert each run's accuracy values into a NumPy array for averaging
        accs = np.array([[acc for _, acc in run] for run in all_runs])
        mean_acc = np.mean(accs, axis=0) * 100

        if method == 'TPC-RP':
            color = 'blue'
        else: 
            color = 'black'
        plt.plot(iterations, mean_acc, label=f"{method}", color=color, marker='o')

    plt.xlabel('Iteration')
    plt.ylabel('Accuracy (%)')
    plt.title('Semi-Supervised Framework')
    plt.legend()
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/semi_supervised_curve.png')

    # Plot the Final Accuracy Bar Chart with Error Bars
    final_means = []
    error_lower = []
    error_upper = []
    
    for method in methods:
        finals = np.array(results[method]['final_acc'])
        mean_val = np.mean(finals) * 100
        lower_err = (np.mean(finals) - np.min(finals)) * 100
        upper_err = (np.max(finals) - np.mean(finals)) * 100

        final_means.append(mean_val)
        error_lower.append(lower_err)
        error_upper.append(upper_err)


    plt.figure(figsize=(8, 6))
    colors = ['black' if m == 'rand' else 'blue' for m in methods]
    yerr = np.array([error_lower, error_upper])
    plt.bar(methods, final_means, yerr=yerr, capsize=5, color=colors)
    plt.ylabel('Accuracy (%)')
    plt.title('Semi-Supervised Framework')
    plt.savefig('results/semi_supervised_bar.png')

################################################################
# TRAINING FINISHED
################################################################

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='')

    '''
    Saving & loading of the model.
    '''
    parser.add_argument('--save_dir', type=str, default='./saved_models')
    parser.add_argument('-sn', '--save_name', type=str, default='flexmatch')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--load_path', type=str, default=None)
    parser.add_argument('-o', '--overwrite', action='store_true')
    parser.add_argument('--use_tensorboard', action='store_true', help='Use tensorboard to plot and save curves, otherwise save the curves locally.')

    '''
    Training Configuration of flexmatch
    '''

    parser.add_argument('--epoch', type=int, default=1)
    parser.add_argument('--num_train_iter', type=int, default=2 ** 20,
                        help='total number of training iterations')
    parser.add_argument('--num_eval_iter', type=int, default=5000,
                        help='evaluation frequency')
    parser.add_argument('-nl', '--num_labels', type=int, default=40)
    parser.add_argument('-bsz', '--batch_size', type=int, default=64)
    parser.add_argument('--uratio', type=int, default=7,
                        help='the ratio of unlabeled data to labeld data in each mini-batch')
    parser.add_argument('--eval_batch_size', type=int, default=1024,
                        help='batch size of evaluation data loader (it does not affect the accuracy)')

    parser.add_argument('--hard_label', type=str2bool, default=True)
    parser.add_argument('--T', type=float, default=0.5)
    parser.add_argument('--p_cutoff', type=float, default=0.95)
    parser.add_argument('--ema_m', type=float, default=0.999, help='ema momentum for eval_model')
    parser.add_argument('--ulb_loss_ratio', type=float, default=1.0)
    parser.add_argument('--use_DA', type=str2bool, default=False)
    parser.add_argument('-w', '--thresh_warmup', type=str2bool, default=True)

    '''
    Optimizer configurations
    '''
    parser.add_argument('--optim', type=str, default='SGD')
    parser.add_argument('--lr', type=float, default=3e-2)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--amp', type=str2bool, default=False, help='use mixed precision training or not')
    parser.add_argument('--clip', type=float, default=0)
    '''
    Backbone Net Configurations
    '''
    parser.add_argument('--net', type=str, default='WideResNet')
    parser.add_argument('--net_from_name', type=str2bool, default=False)
    parser.add_argument('--depth', type=int, default=28)
    parser.add_argument('--widen_factor', type=int, default=2)
    parser.add_argument('--leaky_slope', type=float, default=0.1)
    parser.add_argument('--dropout', type=float, default=0.0)

    '''
    Data Configurations
    '''

    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('-ds', '--dataset', type=str, default='cifar10')
    parser.add_argument('-al', type=str, default='TPC-RP')
    parser.add_argument('--train_sampler', type=str, default='RandomSampler')
    parser.add_argument('-nc', '--num_classes', type=int, default=10)
    parser.add_argument('--num_workers', type=int, default=1)

    '''
    multi-GPUs & Distrbitued Training
    '''

    ## args for distributed training (from https://github.com/pytorch/examples/blob/master/imagenet/main.py)
    parser.add_argument('--world-size', default=1, type=int,
                        help='number of nodes for distributed training')
    parser.add_argument('--rank', default=0, type=int,
                        help='**node rank** for distributed training')
    parser.add_argument('-du', '--dist-url', default='tcp://127.0.0.1:10601', type=str,
                        help='url used to set up distributed training')
    parser.add_argument('--dist-backend', default='nccl', type=str,
                        help='distributed backend')
    parser.add_argument('--seed', default=1, type=int,
                        help='seed for initializing training. ')
    parser.add_argument('--gpu', default=None, type=int,
                        help='GPU id to use.')
    parser.add_argument('--multiprocessing-distributed', type=str2bool, default=True,
                        help='Use multi-processing distributed training to launch '
                             'N processes per node, which has N GPUs. This is the '
                             'fastest way to use PyTorch for either single node or '
                             'multi node data parallel training')
    # config file
    parser.add_argument('--c', type=str, default='')

    args = parser.parse_args()
    over_write_args_from_file(args, args.c)

    main(args)