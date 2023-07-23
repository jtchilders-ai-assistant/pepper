import argparse
import logging
import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_data(data_files):
    dfs = []
    for data_file in data_files:
        df = pd.read_csv(data_file)
        dfs.append(df)

    combined_df = pd.concat(dfs)

    processes = combined_df['process'].unique()

    for process in processes:
        process_df = combined_df[combined_df['process'] == process]

        # First figure with "Event Period [s]"
        plt.figure()
        for label, label_df in process_df.groupby('label'):
            plt.plot(label_df['batch_size'], label_df['Event generation (per event)'], label=label)
        plt.xlabel('batch_size')
        plt.ylabel('Event Period [s]')
        plt.title(process)
        plt.legend()
        plt.xscale('log')
        plt.yscale('log')
        plt.grid(True, which='both', axis='y')
        plt.grid(True, which='major', linestyle='-', alpha=0.7)
        plt.grid(True, which='minor', linestyle='-.', alpha=0.4)
        plt.savefig(os.path.join('plots', f'{process.replace(" ","_")}_period.png'))
        plt.close()

        # Second figure with "Event Rate [1/s]"
        plt.figure()
        for label, label_df in process_df.groupby('label'):
            plt.plot(label_df['batch_size'], 1.0/label_df['Event generation (per event)'], label=label)
        plt.xlabel('batch_size')
        plt.ylabel('Event Rate [1/s]')
        plt.title(process)
        plt.legend()
        plt.xscale('log')
        plt.yscale('log')
        plt.grid(True, which='both', axis='y')
        plt.grid(True, which='major', linestyle='-', alpha=0.7)
        plt.grid(True, which='minor', linestyle='-.', alpha=0.4)
        plt.savefig(os.path.join('plots', f'{process.replace(" ","_")}_rate.png'))
        plt.close()

import numpy as np

def plot_max_event_rate(data_files):
    dfs = []
    for data_file in data_files:
        df = pd.read_csv(data_file)
        # Calculate event rate
        df['Event Rate [1/s]'] = 1.0/df['Event generation (per event)']
        dfs.append(df)

    combined_df = pd.concat(dfs)
    
    max_rate_df = combined_df.groupby(['process', 'label'])['Event Rate [1/s]'].max().reset_index()

    processes = max_rate_df['process'].unique()
    labels = max_rate_df['label'].unique()

    x = np.arange(len(processes))  # the label locations
    width = 0.8 / len(labels)  # the width of the bars

    fig, ax = plt.subplots()
    for i, label in enumerate(labels):
        label_df = max_rate_df[max_rate_df['label'] == label]
        ax.bar(x + i * width, label_df['Event Rate [1/s]'], width, label=label)

    # Add some text for labels, title and custom x-axis tick labels, etc.
    ax.set_ylabel('Max Event Rate [1/s]')
    ax.set_title('Max Event Rate by Process and Architecture')
    ax.set_xticks(x)
    ax.set_xticklabels(processes, rotation=35)
    ax.legend()
    ax.set_yscale('log')
    ax.grid(axis='y', which='major', linestyle='-', linewidth='0.5', color='gray')
    ax.grid(axis='y', which='minor', linestyle=':', linewidth='0.5', color='gray', alpha=0.7)
    plt.minorticks_on()
   #  ax.get_yaxis().set_major_formatter(ScalarFormatter())

    fig.tight_layout()
    plt.savefig(os.path.join('plots', 'max_event_rate.png'))
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Process and plot performance data.')
    parser.add_argument('data_files', metavar='N', type=str, nargs='+',
                        help='CSV data files to be processed')

    args = parser.parse_args()

    # Set up logging
    logging.basicConfig(filename='plot_data.log', level=logging.INFO,
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    logging.info('Starting to process files: %s', ', '.join(args.data_files))

    try:
        plot_data(args.data_files)
        plot_max_event_rate(args.data_files)
        logging.info('Finished processing files')
    except Exception as e:
        logging.error('Error processing files: %s', str(e))


if __name__ == '__main__':
    main()
